# Blame-bench Phase 5, cell A: does training change this model's answers?
#
# WHAT THIS MEASURES
#   Qwen2.5-1.5B-Instruct on the 162 eval cases, before and after a LoRA adapter trained on the 614 pairs.
#   Same prompt text, same five-key answer contract, same parser, same scorer, same greedy decoding.
#   It reports top-1 function, right line number, quote copied exactly, cause category and valid JSON,
#   each with a 95% Wilson interval, with the parse rate and the replies that hit the token cap beside them.
#
# WHAT THIS DOES NOT MEASURE
#   No tool use: blamebench is one call with no tools, so a tool number belongs to blamegate, not here.
#   Nothing about graph versus vector.
#   The Gemini row inside comparison.md is reference only: a different model on different weights, so it is
#   never a before and after. The training effect is the adapter row minus the untuned row, and nothing else.
#
# THREE THINGS THAT MAKE IT FIT A T4
#   1. The base model is loaded in 4-bit nf4 with a second round of quantisation, computed in fp16 because a
#      T4 is Turing and cannot run bf16.
#   2. The prompt goes through the model's own chat template on both passes and in training. An adapter that
#      learns a format the untuned model never saw would measure the format, not the training.
#   3. The untuned model is deleted before training starts and the adapter is trained on a fresh 4-bit copy,
#      because 14.5 GiB does not hold two of them at once.
#
# BEFORE YOU RUN
#   Upload eval_own.jsonl and pairs.jsonl as one Kaggle dataset and add it to the notebook. Accelerator
#   GPU T4 x1, Internet on. comparison.md is written to /kaggle/working with both rows in one table.

import gc
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import date
from importlib.metadata import PackageNotFoundError, version as package_version

# --- the model, the files, the caps -----------------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_LABEL = "Qwen2.5-1.5B-Instruct"
ADAPTER_LABEL = "Qwen2.5-1.5B-Instruct + LoRA adapter"
WORK_DIR = "/kaggle/working"
COMPARISON_NAME = "comparison.md"
UNTUNED_NAME = "answers_untuned.jsonl"
TUNED_NAME = "answers_tuned.jsonl"
ADAPTER_DIR_NAME = "blamebench-lora"
# Measured over all 780 cases with this model's own tokenizer: the longest prompt is 2,958 tokens and the
# longest answer 92, so 3072 holds every case whole, and the chat template adds only a few tokens.
MAX_SEQ_TOKENS = 3072
# A correct answer needs about 62 to 83 tokens, so 320 leaves room for a model that writes a sentence first.
MAX_NEW_TOKENS = 320
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
EXPECTED_CASES = 162
EXPECTED_PAIRS = 614
PACKAGES_TO_CHECK = ["bitsandbytes", "peft", "datasets"]
# One table shape for both rows, and the same shape the LFM row uses.
TABLE_HEADER = ("| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys "
                "| top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
TABLE_RULE = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
# The prompt the benchmark itself sends. If this hash moves, the cell is asking a different question.
PROMPT_SHA256 = "f86082d55084f98f416312f8c38bc1b2b48969d097e247b092a5b347fb3cafb0"

PROMPT_TEMPLATE = """You name the cause of one failing Python test.

A single small edit was made to one function in this repository. Name that function, the exact line that carries the evidence, the kind of cause, and the kind of change that repairs it. You never write the patch.

RULES:
1. Answer with one JSON object and nothing else. No sentence before it, no sentence after it.
2. Use exactly these keys: cause_category, suspect_function, evidence_line, change_type, confidence.
3. cause_category is one of: flip_comparison, swap_operator, wrong_variable, wrong_constant, invert_condition, remove_return.
4. change_type is one of: change_operator, swap_names, change_constant, invert_condition, restore_return.
5. suspect_function is the repo path, two colons, then the function name.
6. evidence_line is the path, a colon, the line number, a colon, then the source text of that line with the leading spaces removed.
7. Copy that line exactly as it appears in the CANDIDATE FUNCTIONS block. Do not correct it, do not reformat it, and do not write the version you would have written. The candidates show the code as it is now, and the evidence line must be a line that exists in that text.
8. When the cause is a wrong operator, constant or variable, quote the line that holds the wrong part, not the line that would replace it.
9. Choose the function from the candidate list below. Never name a function that is not in it.
10. confidence is a number from 0.0 to 1.0.
11. Never guess a line number you did not read in a candidate.

FAILING TEST:
<FAILING_TEST>

TEST OUTPUT:
<SHORT_SUMMARY>

TRACEBACK:
<TRACEBACK>

CANDIDATE FUNCTIONS:
<CANDIDATES>
"""

# The five keys the answer contract requires. A reply missing any of them is not an answer.
REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")
EVIDENCE_PATTERN = re.compile(r"^(?P<path>.+?):(?P<line>\d+):\s*(?P<text>.*)$")

# Gemini's run on the same 162 cases, from results_own_repos.md. Reference only: a different model on
# different weights, so it is never a before and after for the adapter.
GEMINI_REFERENCE = {
    "label": "Gemini 3.1 Flash Lite (reference only, different model)",
    "model": "gemini-3.1-flash-lite",
    "date": "17 December 2026",
    "source": "results_own_repos.md",
    "function": ("0.7099", "[0.6358, 0.7743]"),
    "line": ("0.3704", "[0.2998, 0.4469]"),
    "quote": ("0.1111", "[0.0714, 0.1688]"),
    "category": ("0.5494", "[0.4725, 0.6240]"),
    "valid_json": ("1.0000", "[0.9768, 1.0000]"),
}

# --- step 1: the environment, before the libraries that depend on it ---------------------------

def install_missing_packages() -> None:
    """Install anything the Kaggle image is missing, which has to happen before the imports below."""
    for name in PACKAGES_TO_CHECK:
        try:
            package_version(name)
        except PackageNotFoundError:
            print("installing", name)
            result = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", name])
            if result != 0:
                raise SystemExit("pip could not install " + name + "; turn Internet on and run this cell again")


# Called here as well as in step 1, because the imports below need the packages to be there already.
install_missing_packages()

import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

def check_environment() -> None:
    """What this run will actually use, printed before anything loads."""
    install_missing_packages()
    print("torch", torch.__version__, "| built for cuda", torch.version.cuda)
    print("transformers", transformers.__version__)
    print("bitsandbytes", package_version("bitsandbytes"))
    print("peft", package_version("peft"))
    print("datasets", package_version("datasets"))

# --- step 2: the device, decided once ---------------------------------------------------------

def resolve_device() -> str:
    """The one device this cell runs on, or a stop: on CPU this would half-run for hours and never finish."""
    if not torch.cuda.is_available():
        raise SystemExit("no GPU in this session: set Accelerator to GPU T4 x1 in the notebook settings, "
                         "then run this cell again")
    print("device: cuda,", torch.cuda.get_device_name(0))
    print_gpu_memory("before loading")
    return "cuda"


def print_gpu_memory(label: str) -> None:
    """Free and total GPU memory in GiB, so the run says how close it came to the card's limit."""
    free, total = torch.cuda.mem_get_info()
    print(label, "free", format(free / 1024 ** 3, ".2f"), "GiB of", format(total / 1024 ** 3, ".2f"), "GiB")

# --- step 3: the cases, the pairs, and the prompt they share ----------------------------------

def find_one(names: list, required: bool = True) -> str:
    """The first uploaded file with one of these names, so the notebook does not depend on a folder name."""
    for name in names:
        hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
        if hits:
            return hits[0]
    if required:
        raise SystemExit("nothing named " + " or ".join(names) + " under /kaggle/input")
    return ""

def read_jsonl(path: str) -> list:
    """Every non-empty line of a .jsonl file as one dict, in file order."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_prompt_hash(cases: list) -> None:
    """Stops the run when the prompt has drifted, because a different question is not comparable."""
    digest = hashlib.sha256(build_prompt(cases[0]).encode("utf-8")).hexdigest()
    print("prompt hash of case 1, before the chat template:", digest)
    if digest != PROMPT_SHA256:
        raise SystemExit("the prompt no longer matches the benchmark's prompt, so this run would not be comparable")


def load_data() -> tuple:
    """The 162 eval cases and the 614 training pairs, each with its own count check and a clear stop."""
    eval_path = find_one(["eval_own.jsonl", "eval.jsonl"])
    print("eval cases from", eval_path)
    cases = read_jsonl(eval_path)
    print("eval cases", len(cases))
    if len(cases) != EXPECTED_CASES:
        raise SystemExit("expected " + str(EXPECTED_CASES) + " eval cases, found " + str(len(cases)))
    pairs_path = find_one(["pairs.jsonl"])
    print("training pairs from", pairs_path)
    pairs = read_jsonl(pairs_path)
    print("training pairs", len(pairs))
    if len(pairs) != EXPECTED_PAIRS:
        raise SystemExit("expected " + str(EXPECTED_PAIRS) + " pairs, found " + str(len(pairs)))
    check_prompt_hash(cases)
    return cases, pairs

# --- step 4: the model in 4-bit, with the tokenizer that reads it -----------------------------

def load_tokenizer():
    """The model's own tokenizer, with a pad token and a left cut, because the candidates sit at the end."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # If a prompt ever runs past the limit, keep the end: the candidate functions matter more than the rules block.
    tokenizer.truncation_side = "left"
    return tokenizer


def quant_config() -> BitsAndBytesConfig:
    """4-bit weights in nf4 with a second round of quantisation, computed in fp16 because a T4 has no bf16."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model():
    """A fresh 4-bit copy of the base model, about 1 GiB of weights instead of about 3 GiB in fp16."""
    # 0 is cuda:0, and resolve_device has already stopped the run if there is no GPU to put it on.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config(),
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    model.eval()
    return model

# --- the prompt: the benchmark's own text, wrapped in this model's chat template ---------------

def format_candidates(candidates: list) -> str:
    blocks = []
    for candidate in candidates:
        header = "--- " + candidate["path"] + "::" + candidate["name"]
        header = header + " (lines " + str(candidate["lineno"]) + " to " + str(candidate["end_lineno"]) + ")"
        blocks.append(header + "\n" + candidate["source"])
    return "\n\n".join(blocks)
def build_prompt(case: dict) -> str:
    text = PROMPT_TEMPLATE
    text = text.replace("<FAILING_TEST>", case["failing_test"])
    text = text.replace("<SHORT_SUMMARY>", case["short_summary"].strip())
    text = text.replace("<TRACEBACK>", case["traceback"].strip())
    text = text.replace("<CANDIDATES>", format_candidates(case["candidates"]))
    return text

def chat_prompt(tokenizer, prompt: str) -> str:
    """The benchmark prompt inside the model's own chat template, with the answer turn opened."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# --- the reply parser and the scorer, the same ones the LFM row uses --------------------------

def object_at(text: str, start: int) -> str:
    """The balanced {...} that opens at start, ignoring braces inside strings, or an empty string."""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return ""
def dicts_in(text: str) -> list:
    """Every balanced object in the text that parses as a JSON dict, in the order they appear."""
    found = []
    index = text.find("{")
    while index >= 0:
        block = object_at(text, index)
        if block:
            try:
                parsed = json.loads(block)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                found.append(parsed)
            index = text.find("{", index + len(block))
            continue
        index = text.find("{", index + 1)
    return found
def parse_answer(text: str) -> dict:
    """The answer object in a reply, preferring a complete five-key one, or an empty dict."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        rows = cleaned.splitlines()[1:]
        if rows and rows[-1].strip().startswith("```"):
            rows = rows[:-1]
        cleaned = "\n".join(rows).strip()
    candidates = dicts_in(cleaned)
    for candidate in candidates:
        if all(key in candidate for key in REQUIRED_KEYS):
            return candidate
    if not candidates:
        return {}
    return candidates[0]
def parse_status(answer: dict) -> str:
    """answered, missing_keys or no_json, so an object without the five keys is never counted as answered."""
    if not answer:
        return "no_json"
    for key in REQUIRED_KEYS:
        if key not in answer:
            return "missing_keys"
    return "answered"
def score_answer(answer: dict, case: dict) -> dict:
    function_ok = str(answer.get("suspect_function", "")).strip() == case["module"] + "::" + case["function"]
    number_ok = False
    line_ok = False
    match = EVIDENCE_PATTERN.match(str(answer.get("evidence_line", "")).strip())
    if match is not None:
        number_ok = int(match.group("line")) == case["line"]
        line_ok = number_ok and match.group("text").strip() == case["line_before"].strip()
    confidence = answer.get("confidence")
    confidence_ok = isinstance(confidence, (int, float)) and 0.0 <= float(confidence) <= 1.0
    return {
        "valid_json": False,
        "function_correct": function_ok,
        "line_number_correct": number_ok,
        "line_correct": line_ok,
        "category_correct": answer.get("cause_category") == case["kind"],
        "change_type_correct": answer.get("change_type") == case["change_type"],
        "confidence_ok": confidence_ok,
    }
def count_status(rows: list, status: str) -> int:
    """How many rows ended in one parse state: answered, missing_keys or no_json."""
    return sum(1 for row in rows if row.get("parse") == status)
def answered_rows(rows: list) -> list:
    """Only the rows whose reply was a complete five-key answer, which are the only ones scored."""
    return [row for row in rows if row.get("parse") == "answered"]
def rate(rows: list, key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(1 for row in rows if row["score"].get(key)) / len(rows), 4)
def interval(rows: list, key: str) -> str:
    total = len(rows)
    if not total:
        return "n/a"
    hits = sum(1 for row in rows if row["score"].get(key))
    z = 1.96
    p = hits / total
    spread = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / spread
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / spread
    return "[" + format(centre - half, ".4f") + ", " + format(centre + half, ".4f") + "]"
def metric_cells(rows: list, with_valid_json: bool = True) -> str:
    """The accuracy columns for one run, each with its interval, over the cases it answered."""
    answered = answered_rows(rows)
    cells = []
    for key in ["function_correct", "line_number_correct", "line_correct", "category_correct"]:
        cells.append(format(rate(answered, key), ".4f") + " " + interval(answered, key))
    if not with_valid_json:
        return " | ".join(cells)
    # A reply that never parsed is invalid JSON, so this one is counted over every case asked.
    cells.append(format(rate(rows, "valid_json"), ".4f") + " " + interval(rows, "valid_json"))
    return " | ".join(cells)

# --- step 5 and step 7: one scoring pass, used for both models --------------------------------

def over_limit(tokenizer, prompt: str) -> bool:
    """Whether this prompt is longer than the model is allowed to read, which is printed rather than hidden."""
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > MAX_SEQ_TOKENS


def generate(model, tokenizer, prompt: str, device: str):
    """One greedy reply, one case at a time, plus whether the reply ran into the token cap."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_TOKENS).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    hit_cap = int(new_tokens.shape[0]) >= MAX_NEW_TOKENS
    del inputs, out
    return text, hit_cap


def score_model(model, tokenizer, cases: list, answer_path: str, device: str, label: str) -> list:
    """Asks the model every case once, in order, and writes one record per case as it goes."""
    prompts = []
    for case in cases:
        prompts.append(chat_prompt(tokenizer, build_prompt(case)))
    cut = 0
    for prompt in prompts:
        if over_limit(tokenizer, prompt):
            cut = cut + 1
    print("eval prompts cut for length:", cut, "of", len(cases))
    rows = []
    with open(answer_path, "w", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            text, hit_cap = generate(model, tokenizer, prompts[index], device)
            answer = parse_answer(text)
            status = parse_status(answer)
            score = score_answer(answer, case)
            # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
            score["valid_json"] = status == "answered"
            row = {"i": index, "case": case["module"] + "::" + case["function"], "answer": answer,
                   "parse": status, "score": score, "hit_token_cap": hit_cap, "reply": text[:300]}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                print("scored", index + 1, "of", len(cases))
    print_parse_counts(label, rows)
    return rows


def print_parse_counts(label: str, rows: list) -> None:
    """The parse numbers of one run on one line, so a template problem cannot be read as a weak model."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    print(label, answered, "of", asked, "| parse rate", format(parse_rate, ".4f"),
          "| cap hits", cap_hits, "| no JSON", count_status(rows, "no_json"),
          "| missing keys", count_status(rows, "missing_keys"))
    if asked and answered < asked // 2:
        print("WARNING: more than half the replies were not a complete five-key answer. Read the replies in the "
              "answers file before trusting anything below.")

# --- step 6: the adapter ----------------------------------------------------------------------

def encode_pair(tokenizer, pair: dict) -> dict:
    """One training example as token ids: the prompt masked out, the answer tokens the only labels."""
    prompt_ids = tokenizer(chat_prompt(tokenizer, pair["prompt"]), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(json.dumps(pair["answer"], ensure_ascii=False) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    room = MAX_SEQ_TOKENS - len(answer_ids)
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def build_dataset(tokenizer, pairs: list) -> Dataset:
    """Every pair encoded, with the count of prompts that had to be cut printed beside it."""
    cut = 0
    for pair in pairs:
        if over_limit(tokenizer, chat_prompt(tokenizer, pair["prompt"])):
            cut = cut + 1
    print("training prompts cut for length:", cut, "of", len(pairs))
    encoded = []
    for pair in pairs:
        encoded.append(encode_pair(tokenizer, pair))
    return Dataset.from_list(encoded)


class PadCollator:
    """Pads each batch to its longest sequence, the one piece of shared state being the pad token id."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list) -> dict:
        width = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        labels = []
        attention = []
        for item in batch:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append([1] * len(item["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attention)}


def train_adapter(tokenizer, pairs: list):
    """Trains the LoRA on a fresh 4-bit copy of the base model, saves it, and returns the trained model."""
    model = load_model()
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    tuned_model = get_peft_model(model, lora)
    # Checkpointing trades a second forward pass for the stored activations, which is the trade this T4 needs.
    tuned_model.gradient_checkpointing_enable()
    # Checkpointing and the key/value cache cannot both be on while the weights are being updated.
    tuned_model.config.use_cache = False
    tuned_model.print_trainable_parameters()
    dataset = build_dataset(tokenizer, pairs)
    adapter_dir = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    args = TrainingArguments(output_dir=adapter_dir, num_train_epochs=EPOCHS,
                             per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,
                             learning_rate=LEARNING_RATE, logging_steps=10, save_strategy="no", fp16=True,
                             report_to="none")
    trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset,
                      data_collator=PadCollator(tokenizer.pad_token_id))
    trainer.train()
    tuned_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print("adapter written to", adapter_dir, sorted(os.listdir(adapter_dir)))
    tuned_model.eval()
    return tuned_model

# --- step 8: the two rows, one table ----------------------------------------------------------

def row_line(label: str, rows: list) -> str:
    """One table row: the parse numbers first, then every accuracy column with its interval."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    return ("| " + label + " | " + str(asked) + " | " + str(answered) + " | " + format(parse_rate, ".4f")
            + " | " + str(cap_hits) + " | " + str(count_status(rows, "no_json"))
            + " | " + str(count_status(rows, "missing_keys")) + " | " + metric_cells(rows) + " |")


def reference_row() -> str:
    """Gemini's own run on the same 162 cases, kept apart from the two runs this cell makes."""
    cells = []
    for key in ["function", "line", "quote", "category", "valid_json"]:
        value, spread = GEMINI_REFERENCE[key]
        cells.append(value + " " + spread)
    return ("| " + GEMINI_REFERENCE["label"] + " | 162 | 162 | 1.0000 | n/a | 0 | 0 | "
            + " | ".join(cells) + " |")


def write_comparison(untuned_rows: list, tuned_rows: list, pair_count: int) -> str:
    """Writes comparison.md and returns its path: every case asked, then the paired subset, then what it means."""
    paired = []
    for left, right in zip(untuned_rows, tuned_rows):
        if left.get("parse") == "answered" and right.get("parse") == "answered":
            paired.append((left, right))
    untuned_paired = []
    tuned_paired = []
    for left, right in paired:
        untuned_paired.append(left)
        tuned_paired.append(right)
    lines = []
    lines.append("# Phase 5: the same model before and after training")
    lines.append("")
    lines.append("Model " + MODEL_ID + ", scored on " + date.today().isoformat() + ". LoRA r=" + str(LORA_R)
                 + ", alpha=" + str(LORA_ALPHA) + ", " + str(EPOCHS) + " epochs over " + str(pair_count)
                 + " training pairs. Greedy decoding, " + str(MAX_NEW_TOKENS) + " new tokens, "
                 + str(MAX_SEQ_TOKENS) + " token sequences, the model's own chat template on both passes, "
                 "the benchmark's own prompt and scorer for both.")
    lines.append("")
    lines.append("Every case the model was asked, with the parse numbers beside the accuracy columns:")
    lines.append("")
    lines.append(TABLE_HEADER)
    lines.append(TABLE_RULE)
    lines.append(row_line(MODEL_LABEL, untuned_rows))
    lines.append(row_line(ADAPTER_LABEL, tuned_rows))
    lines.append(reference_row())
    lines.append("")
    lines.append("Cases both runs answered: " + str(len(untuned_paired)) + " of " + str(len(untuned_rows)) + ".")
    lines.append("")
    lines.append("| run | cases | top-1 function | right line number | quote copied exactly | cause category |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    lines.append("| " + MODEL_LABEL + " | " + str(len(untuned_paired)) + " | "
                 + metric_cells(untuned_paired, with_valid_json=False) + " |")
    lines.append("| " + ADAPTER_LABEL + " | " + str(len(tuned_paired)) + " | "
                 + metric_cells(tuned_paired, with_valid_json=False) + " |")
    lines.append("")
    lines.append("Accuracy is computed on answered cases only, so a reply that never became an answer is left out "
                 "of the accuracy columns and counted in its own columns instead.")
    lines.append("")
    lines.append("parse rate is answered divided by cases asked. cap hits counts the replies that ran into the "
                 + str(MAX_NEW_TOKENS) + " token limit: a reply cut there loses its JSON, which shows up in the "
                 "parse numbers rather than in the accuracy columns.")
    lines.append("")
    lines.append("95% Wilson intervals. A case counts as answered only when its reply was a complete five-key "
                 "object; replies with no JSON, and replies that parsed but were missing one or more of the five "
                 "keys, are counted on their own and left out of the accuracy columns, because a reply that never "
                 "became an answer is not a wrong answer.")
    lines.append("")
    lines.append("quote copied exactly means the model reproduced the pre-fix line's text character for character. "
                 "It is a stricter measure than right line number and always lower: a model can pick the correct "
                 "line and still write the text it would have written instead of the text that is there.")
    lines.append("")
    lines.append("The Gemini row is reference only. It is a different model on different weights, from "
                 + GEMINI_REFERENCE["source"] + " (" + GEMINI_REFERENCE["model"] + ", " + GEMINI_REFERENCE["date"]
                 + ", the same 162 cases and the same prompt). Never subtract it from anything: the training effect "
                 "is the adapter row minus the untuned row, and nothing else.")
    path = os.path.join(WORK_DIR, COMPARISON_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path

# --- one entry point --------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("Phase 5, cell A: Qwen2.5-1.5B-Instruct before and after a LoRA adapter")
    print("measures: top-1 function, right line number, quote copied exactly, cause category, valid JSON,")
    print("          with parse rate and cap hits beside them, each accuracy column with a 95% interval")
    print("does not measure: tool use, graph-versus-vector, anything the Gemini row would stand in for")
    print("=" * 78)
    print("model:", MODEL_ID)
    print("step 1: the environment")
    check_environment()
    print("step 2: the device")
    device = resolve_device()
    print("step 3: the cases and the pairs")
    cases, pairs = load_data()
    print("step 4: the model in 4-bit")
    tokenizer = load_tokenizer()
    model = load_model()
    print_gpu_memory("after loading")
    print("step 5: scoring the untuned model on", len(cases), "cases")
    untuned = score_model(model, tokenizer, cases, os.path.join(WORK_DIR, UNTUNED_NAME), device, "untuned")
    # The untuned model is finished with, and the adapter needs the memory it was holding.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print_gpu_memory("after the untuned pass")
    print("step 6: training the LoRA on", len(pairs), "pairs")
    tuned_model = train_adapter(tokenizer, pairs)
    print_gpu_memory("after training")
    print("step 7: scoring the adapter on the same", len(cases), "cases")
    tuned = score_model(tuned_model, tokenizer, cases, os.path.join(WORK_DIR, TUNED_NAME), device, "adapter")
    print("step 8: writing comparison.md")
    path = write_comparison(untuned, tuned, len(pairs))
    print("")
    print(open(path, encoding="utf-8").read())
    print("wrote", path, "and the two answer files")
    print("step 9: freeing the GPU")
    del tuned_model
    gc.collect()
    torch.cuda.empty_cache()
    print_gpu_memory("after the run")


if __name__ == "__main__":
    main()
