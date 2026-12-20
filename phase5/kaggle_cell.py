# Blame-bench Phase 5: does training change this model's answers?
#
# The untuned Qwen2.5-1.5B-Instruct is scored first, then trained with a LoRA, then scored again.
# Both runs get the same 162 eval cases, the same prompt text, the same greedy decoding and the same scorer.
# Gemini is not in this notebook. It is a different model, so its number is a reference row in the README,
# never a before and after.
#
# Before you run: upload pairs.jsonl and eval_own.jsonl as one Kaggle dataset and add it to the notebook,
# then set Accelerator to GPU T4 x1 and turn Internet on. If pairs.jsonl is missing the cell builds the
# same 614 pairs from data/train_own.jsonl instead, so either file works.

import glob
import hashlib
import json
import math
import os
import re
from datetime import date

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "/kaggle/working/blamebench-lora"
COMPARISON = "/kaggle/working/comparison.md"
UNTUNED_ANSWERS = "/kaggle/working/answers_untuned.jsonl"
TUNED_ANSWERS = "/kaggle/working/answers_tuned.jsonl"
MAX_INPUT_TOKENS = 4096
# A correct answer needs about 62 to 83 tokens, so 160 left no room for a model that writes a sentence first.
MAX_NEW_TOKENS = 320
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
EXPECTED_CASES = 162
EXPECTED_PAIRS = 614
# The prompt the benchmark itself sends. If this hash moves, the notebook is asking a different question.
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

CAUSE_TO_CHANGE = {
    "flip_comparison": "change_operator",
    "swap_operator": "change_operator",
    "wrong_variable": "swap_names",
    "wrong_constant": "change_constant",
    "invert_condition": "invert_condition",
    "remove_return": "restore_return",
}
CAUSE_CATEGORIES = tuple(CAUSE_TO_CHANGE)
EVIDENCE_PATTERN = re.compile(r"^(?P<path>.+?):(?P<line>\d+):\s*(?P<text>.*)$")
# The five keys the answer contract requires. A reply missing any of them is not an answer.
REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")

# Gemini's run on the same 162 cases, from results_own_repos.md. Reference only: a different
# model on different weights, so it is never a before and after for the adapter.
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

def find_one(names: list, required: bool = True) -> str:
    """The first uploaded file with one of these names, so the notebook does not depend on a folder name."""
    for name in names:
        hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
        if hits:
            return hits[0]
    if required:
        raise SystemExit("nothing named " + " or ".join(names) + " under /kaggle/input")
    return ""


EVAL_FILE = find_one(["eval_own.jsonl", "eval.jsonl"])
print("eval cases from", EVAL_FILE)
eval_cases = [json.loads(line) for line in open(EVAL_FILE, encoding="utf-8") if line.strip()]
print("eval cases", len(eval_cases))
if len(eval_cases) != EXPECTED_CASES:
    raise SystemExit("expected " + str(EXPECTED_CASES) + " eval cases, found " + str(len(eval_cases)))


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


first_prompt_hash = hashlib.sha256(build_prompt(eval_cases[0]).encode("utf-8")).hexdigest()
print("prompt hash of case 1:", first_prompt_hash)
if first_prompt_hash != PROMPT_SHA256:
    raise SystemExit("the prompt no longer matches the benchmark's prompt, so this run would not be comparable")


def label_problem(case: dict) -> str:
    kind = case.get("kind")
    if kind not in CAUSE_CATEGORIES:
        return "kind is not one of the six"
    if case.get("change_type") != CAUSE_TO_CHANGE[kind]:
        return "change_type does not match the kind"
    if not case.get("module") or not case.get("function"):
        return "no module or function"
    line = case.get("line")
    if not isinstance(line, int) or line < 1:
        return "no line number"
    line_before = str(case.get("line_before", "")).strip()
    if not line_before:
        return "no line_before text"
    if line_before == str(case.get("line_after", "")).strip():
        return "the visible line did not change"
    if not case.get("candidates"):
        return "no candidate functions"
    if not case.get("failing_test") or not case.get("traceback"):
        return "no failing test or traceback"
    return ""


def build_pair(case: dict) -> dict:
    answer = {
        "cause_category": case["kind"],
        "suspect_function": case["module"] + "::" + case["function"],
        "evidence_line": case["module"] + ":" + str(case["line"]) + ": " + case["line_before"].strip(),
        "change_type": case["change_type"],
        "confidence": 1.0,
    }
    return {"prompt": build_prompt(case), "answer": answer}


PAIRS_FILE = find_one(["pairs.jsonl"], required=False)
if PAIRS_FILE:
    pairs = [json.loads(line) for line in open(PAIRS_FILE, encoding="utf-8") if line.strip()]
    print("training pairs read from", PAIRS_FILE)
else:
    TRAIN_FILE = find_one(["train_own.jsonl", "train.jsonl"])
    train_cases = [json.loads(line) for line in open(TRAIN_FILE, encoding="utf-8") if line.strip()]
    pairs = [build_pair(case) for case in train_cases if not label_problem(case)]
    print("training pairs built from", TRAIN_FILE, "cases", len(train_cases), "refused", len(train_cases) - len(pairs))
print("training pairs", len(pairs))
if len(pairs) != EXPECTED_PAIRS:
    raise SystemExit("expected " + str(EXPECTED_PAIRS) + " pairs, built " + str(len(pairs)))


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


def over_limit(prompt: str) -> bool:
    """Whether this prompt is longer than the model is allowed to read, which is printed rather than hidden."""
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > MAX_INPUT_TOKENS


def generate(model, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run_eval(model, cases: list, answer_path: str) -> list:
    rows = []
    cut = sum(1 for case in cases if over_limit(build_prompt(case)))
    print("eval prompts cut for length:", cut, "of", len(cases))
    with open(answer_path, "w", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            text = generate(model, build_prompt(case))
            answer = parse_answer(text)
            status = parse_status(answer)
            score = score_answer(answer, case)
            # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
            score["valid_json"] = status == "answered"
            row = {"i": index, "case": case["module"] + "::" + case["function"], "answer": answer,
                   "parse": status, "score": score, "reply": text[:300]}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                print("scored", index + 1, "of", len(cases))
    return rows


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


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# If a prompt ever runs past the limit, keep the end: the candidate functions matter more than the rules block.
tokenizer.truncation_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map={"": 0})
model.eval()
print("step 1: scoring the untuned model on", len(eval_cases), "cases")
untuned = run_eval(model, eval_cases, UNTUNED_ANSWERS)
untuned_answered = count_status(untuned, "answered")
print("untuned answered", untuned_answered, "| no JSON", count_status(untuned, "no_json"),
      "| missing keys", count_status(untuned, "missing_keys"))
if untuned_answered < len(untuned) // 2:
    print("WARNING: more than half the replies were not a complete five-key answer. Read the replies in",
          UNTUNED_ANSWERS, "before trusting anything below.")


def encode(pair: dict) -> dict:
    prompt_ids = tokenizer(pair["prompt"] + "\n\n", add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(json.dumps(pair["answer"], ensure_ascii=False) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    room = MAX_INPUT_TOKENS - len(answer_ids)
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch: list) -> dict:
    width = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention = []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(attention)}


print("step 2: training the LoRA on", len(pairs), "pairs")
cut_pairs = sum(1 for pair in pairs if over_limit(pair["prompt"]))
print("training prompts cut for length:", cut_pairs, "of", len(pairs))
dataset = Dataset.from_list([encode(pair) for pair in pairs])
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
tuned_model = get_peft_model(model, lora)
tuned_model.print_trainable_parameters()
args = TrainingArguments(output_dir=OUTPUT_DIR, num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_SIZE,
                         gradient_accumulation_steps=GRAD_ACCUM, learning_rate=LEARNING_RATE, logging_steps=10,
                         save_strategy="no", fp16=True, report_to="none")
trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset, data_collator=collate)
trainer.train()
tuned_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("adapter written to", OUTPUT_DIR, sorted(os.listdir(OUTPUT_DIR)))

tuned_model.eval()
print("step 3: scoring the adapter on the same", len(eval_cases), "cases")
tuned = run_eval(tuned_model, eval_cases, TUNED_ANSWERS)
tuned_answered = count_status(tuned, "answered")
print("adapter answered", tuned_answered, "| no JSON", count_status(tuned, "no_json"),
      "| missing keys", count_status(tuned, "missing_keys"))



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


def reference_row() -> str:
    """Gemini's own run on the same 162 cases, kept apart from the two runs this notebook makes."""
    cells = []
    for key in ["function", "line", "quote", "category", "valid_json"]:
        value, spread = GEMINI_REFERENCE[key]
        cells.append(value + " " + spread)
    return ("| " + GEMINI_REFERENCE["label"] + " | 162 | 162 | 0 | 0 | " + " | ".join(cells) + " |")


def comparison_text(untuned_rows: list, tuned_rows: list, pair_count: int) -> str:
    """One markdown page: every case asked, then the paired subset, then what the rows mean."""
    # Cases both runs answered, so the paired table is never two different subsets.
    paired = [(left, right) for left, right in zip(untuned_rows, tuned_rows)
              if left.get("parse") == "answered" and right.get("parse") == "answered"]
    untuned_paired = [item[0] for item in paired]
    tuned_paired = [item[1] for item in paired]
    lines = []
    lines.append("# Phase 5: the same model before and after training")
    lines.append("")
    lines.append("Model " + MODEL_ID + ", scored on " + date.today().isoformat() + ". LoRA r=16, alpha=32, "
                 + str(EPOCHS) + " epochs over " + str(pair_count) + " training pairs. Greedy decoding, "
                 + str(MAX_NEW_TOKENS) + " new tokens, the benchmark's own prompt and scorer for both runs.")
    lines.append("")
    lines.append("Every case the model was asked, with parse failures counted separately:")
    lines.append("")
    lines.append("| run | cases asked | answered | no JSON | missing keys | top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, rows in [("untuned Qwen2.5-1.5B-Instruct", untuned_rows), ("adapter (LoRA, after training)", tuned_rows)]:
        lines.append("| " + label + " | " + str(len(rows)) + " | " + str(count_status(rows, "answered"))
                     + " | " + str(count_status(rows, "no_json")) + " | " + str(count_status(rows, "missing_keys"))
                     + " | " + metric_cells(rows) + " |")
    lines.append(reference_row())
    lines.append("")
    lines.append("Cases both runs answered: " + str(len(untuned_paired)) + " of " + str(len(untuned_rows)) + ".")
    lines.append("")
    lines.append("| run | cases | top-1 function | right line number | quote copied exactly | cause category |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for label, rows in [("untuned Qwen2.5-1.5B-Instruct", untuned_paired), ("adapter (LoRA, after training)", tuned_paired)]:
        lines.append("| " + label + " | " + str(len(rows)) + " | " + metric_cells(rows, with_valid_json=False) + " |")
    lines.append("")
    lines.append("95% Wilson intervals. A case counts as answered only when its reply was a complete five-key "
                 "object; replies with no JSON, and replies that parsed but were missing one or more of the five "
                 "keys, are counted on their own and left out of the accuracy columns, because a reply that never "
                 "became an answer is not a wrong answer. Valid JSON is the share of cases asked whose reply was a "
                 "complete five-key object, so it equals answered divided by cases asked.")
    lines.append("")
    lines.append("quote copied exactly means the model reproduced the pre-fix line's text character for character. "
                 "It is a stricter measure than right line number and always lower: a model can pick the correct "
                 "line and still write the text it would have written instead of the text that is there.")
    lines.append("")
    lines.append("The Gemini row is reference only. It is a different model on different weights, from "
                 + GEMINI_REFERENCE["source"] + " (" + GEMINI_REFERENCE["model"] + ", " + GEMINI_REFERENCE["date"]
                 + ", the same 162 cases and the same prompt). Never subtract it from anything: the training effect "
                 "is the adapter row minus the untuned row, and nothing else.")
    return "\n".join(lines)


text = comparison_text(untuned, tuned, len(pairs))
open(COMPARISON, "w", encoding="utf-8").write(text + "\n")
print("")
print(text)
print("wrote", COMPARISON, UNTUNED_ANSWERS, TUNED_ANSWERS)
