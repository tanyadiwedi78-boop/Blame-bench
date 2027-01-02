# Blame-bench Phase 5, cell D: LFM2.5-2.6B before and after a LoRA adapter.
#
# Two lines in the Kaggle log look like errors and are not:
#   causal-conv1d: transformers looks for the fast convolution kernel, does not find it, and runs the same
#     convolution in plain PyTorch. Same maths, slower. Do not pip install it into a session that is
#     already running; it compiles CUDA code and needs a fresh session.
#   flash attention: a T4 is Turing, which cannot run it, so the model is pinned to sdpa, the fastest
#     attention path a T4 has. Attention layers and conv blocks are separate paths: the LoRA is attached
#     to the attention projections only, and the conv blocks are trained not at all.


import csv
import gc
import glob
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import date
from importlib.metadata import PackageNotFoundError, version as package_version

# --- the model, the files, the caps -----------------------------------------------------------

MODEL_ID = "LiquidAI/LFM2.5-2.6B"
MODEL_LABEL = "LFM2.5-2.6B (untuned, 4-bit)"
ADAPTER_LABEL = "LFM2.5-2.6B + LoRA adapter"
WORK_DIR = "/kaggle/working"
REPORT_NAME = "comparison_lfm_lora.md"
UNTUNED_NAME = "answers_untuned_lfm25.jsonl"
TUNED_NAME = "answers_tuned_lfm25.jsonl"
ADAPTER_DIR_NAME = "blamebench-lora-lfm25"
# The account the HF_TOKEN belongs to. check_hub_access stops the run in the first minute when they differ.
ADAPTER_REPO_ID = "Tanya0706/blamebench-lora-lfm25"
# LFM2.5 needs transformers 5 or newer. On 4.x the config loads but drops the model's rope_parameters,
# so the position encoding falls back to 1e6 instead of the model's 1e7: no error, wrong answers.
MIN_TRANSFORMERS_MAJOR = 5
MIN_TRANSFORMERS_MINOR = 0
# A T4 is Turing: flash attention needs sm_80 or newer, so sdpa is the fastest attention path it can run.
ATTN_IMPLEMENTATION = "sdpa"
# The Qwen run's sequence cap. A prompt that does not fit is raised to the next cap and printed.
MAX_SEQ_TOKENS = 3072
RAISED_SEQ_TOKENS = 4096
# LFM2.5 always opens its answer with a think block, so the Qwen run's 320 tokens would cut most replies.
MAX_NEW_TOKENS = 1024
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
EXPECTED_CASES = 162
EXPECTED_PAIRS = 614
# One seed for the pair split and for training, so a rerun gives the same adapter and the same numbers.
SEED = 42
VALIDATION_PAIRS = 60
TRAINING_LOG_NAME = "training_log.csv"
DIAGNOSTIC_PAIRS = 2
# The preflight is one training step and one reply on a tiny slice, so a broken night shows up early.
PREFLIGHT_PAIRS = 8
PREFLIGHT_ONLY = False
PACKAGES_TO_CHECK = ["bitsandbytes", "peft", "datasets", "accelerate", "huggingface_hub"]
# One table shape for all four rows, and the same shape the Qwen cell wrote.
TABLE_HEADER = ("| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys "
                "| top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
TABLE_RULE = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
# The prompt the benchmark itself sends. If this hash moves, the cell is asking a different question.
PROMPT_SHA256 = "f86082d55084f98f416312f8c38bc1b2b48969d097e247b092a5b347fb3cafb0"
# The harness this cell reuses, cloned from the branch the cell itself lives on.
REPO_URL = "https://github.com/tanyadiwedi78-boop/Blame-bench.git"
# If this branch is deleted after merging, repoint this constant first: main has no pairs.jsonl.
REPO_BRANCH = "fix/phase5-cells"
HARNESS_DIR = "/kaggle/working/blame-bench"

# The five keys the answer contract requires. A reply missing any of them is not an answer.
REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")

# The two Qwen rows, copied from comparison.md on 26 December 2026. Never re-measured here.
QWEN_UNTUNED = {
    "label": "Qwen2.5-1.5B-Instruct",
    "asked": 162, "answered": 152, "cap_hits": 0, "no_json": 10, "missing_keys": 0,
    "function": "0.5000 [0.4215, 0.5785]",
    "line": "0.0000 [0.0000, 0.0247]",
    "quote": "0.0000 [0.0000, 0.0247]",
    "category": "0.0395 [0.0182, 0.0834]",
    "valid_json": "0.9383 [0.8901, 0.9661]",
}
QWEN_ADAPTER = {
    "label": "Qwen2.5-1.5B-Instruct + LoRA adapter",
    "asked": 162, "answered": 161, "cap_hits": 0, "no_json": 1, "missing_keys": 0,
    "function": "0.6646 [0.5886, 0.7329]",
    "line": "0.3106 [0.2442, 0.3858]",
    "quote": "0.2112 [0.1552, 0.2806]",
    "category": "0.3913 [0.3193, 0.4684]",
    "valid_json": "0.9938 [0.9659, 0.9989]",
}
# The paired table in comparison.md: the 151 cases both Qwen runs answered.
QWEN_PAIRED_CASES = 151
QWEN_PAIRED_UNTUNED = "0.5033 [0.4245, 0.5820]"
QWEN_PAIRED_ADAPTER = "0.6556 [0.5768, 0.7267]"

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


def transformers_is_new_enough() -> bool:
    """Whether the installed transformers knows the lfm2 architecture, which is the whole run's floor."""
    try:
        installed = package_version("transformers")
    except PackageNotFoundError:
        installed = ""
    print("transformers installed:", installed or "none")
    if not installed:
        return False
    parts = installed.split(".")
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    if major > MIN_TRANSFORMERS_MAJOR:
        return True
    if major == MIN_TRANSFORMERS_MAJOR and minor >= MIN_TRANSFORMERS_MINOR:
        return True
    return False


def ensure_transformers() -> None:
    """Installs a transformers that carries Lfm2ForCausalLM, or stops with the exact reason."""
    install_missing_packages()
    if transformers_is_new_enough():
        return
    wanted = "transformers>=" + str(MIN_TRANSFORMERS_MAJOR) + "." + str(MIN_TRANSFORMERS_MINOR) + ".0"
    print("installing", wanted, "because LFM2.5 needs transformers 5 or newer")
    result = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", wanted])
    if result != 0:
        raise SystemExit("pip could not install " + wanted + "; turn Internet on and run this cell again")
    if not transformers_is_new_enough():
        raise SystemExit("transformers is still older than " + wanted + " after the install; "
                         "restart the session and run this cell again")


# Called here as well as in step 1, because the imports below need the packages to be there already.
ensure_transformers()

import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)


def set_seeds() -> None:
    """Fixes every random source this run uses, so a rerun gives the same split, order and dropout draws."""
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    set_seed(SEED)
    print("seed:", SEED, "| the same seed gives the same split and the same order; the 4-bit kernels can still "
          "differ in the last bits, so read a rerun as reproducible to within rounding")


def conv_kernel_state() -> str:
    """Whether the fast causal-conv1d kernel is there; without it the conv blocks run in plain PyTorch."""
    if importlib.util.find_spec("causal_conv1d") is None:
        return "plain PyTorch, because causal-conv1d is not installed (the warning in the log is this fallback)"
    return "the causal-conv1d kernel, because it is installed"


def check_environment() -> None:
    """What this run will actually use, printed before anything loads."""
    print("torch", torch.__version__, "| built for cuda", torch.version.cuda)
    print("transformers", transformers.__version__)
    print("bitsandbytes", package_version("bitsandbytes"))
    print("peft", package_version("peft"))
    print("datasets", package_version("datasets"))
    print("attention:", ATTN_IMPLEMENTATION, "| conv blocks:", conv_kernel_state())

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

# --- step 3: the harness, the cases and the pairs ---------------------------------------------

def run_command(command: list) -> int:
    """Run one command with its output shown, and return its exit code."""
    print("$", " ".join(command))
    return subprocess.call(command)


def clone_harness() -> None:
    """Clone the repo this cell was written on, so the cell imports her code instead of copying it."""
    if os.path.isdir(os.path.join(HARNESS_DIR, "blamebench")):
        print("harness already at", HARNESS_DIR)
    else:
        code = run_command(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, HARNESS_DIR])
        if code != 0:
            print("branch", REPO_BRANCH, "is not there any more, so the default branch is used instead")
            code = run_command(["git", "clone", "--depth", "1", REPO_URL, HARNESS_DIR])
        if code != 0:
            raise SystemExit("git could not clone the harness: turn Internet on and rerun")
    sys.path.insert(0, HARNESS_DIR)
    import blamebench
    print("harness imported from", blamebench.__file__)


def find_uploaded(names: list) -> str:
    """The first uploaded file with one of these names under /kaggle/input, or an empty string."""
    for name in names:
        hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
        if hits:
            return hits[0]
    return ""


def read_jsonl(path: str) -> list:
    """Every non-empty line of a .jsonl file as one dict, in file order."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_eval_cases() -> list:
    """The 162 eval cases: the uploaded file when it is there, otherwise the split rebuilt from the repo."""
    uploaded = find_uploaded(["eval_own.jsonl", "eval.jsonl"])
    if uploaded:
        print("eval cases from the uploaded file:", uploaded)
        cases = read_jsonl(uploaded)
    else:
        print("no eval_own.jsonl uploaded, so the split is rebuilt from cases/cases_own_repos.jsonl with seed 42")
        cases = rebuild_eval_split()
    print("eval cases:", len(cases))
    if len(cases) != EXPECTED_CASES:
        raise SystemExit("expected " + str(EXPECTED_CASES) + " eval cases, found " + str(len(cases)))
    return cases


def rebuild_eval_split() -> list:
    """The eval half of the same split the Qwen run used: seed 42, split by function, 20 percent held out."""
    from blamebench.cases import read_cases, split_cases
    from pathlib import Path
    cases_path = Path(HARNESS_DIR) / "cases" / "cases_own_repos.jsonl"
    all_cases = read_cases(cases_path)
    print("cases in the repo:", len(all_cases))
    _train, held_out = split_cases(all_cases, 42, 0.8)
    return held_out


def load_pairs() -> list:
    """The 614 training pairs: the uploaded file when it is there, otherwise the copy in the repo."""
    uploaded = find_uploaded(["pairs.jsonl"])
    if uploaded:
        print("training pairs from the uploaded file:", uploaded)
        pairs = read_jsonl(uploaded)
    else:
        path = os.path.join(HARNESS_DIR, "pairs.jsonl")
        print("no pairs.jsonl uploaded, so the copy in the repo is used:", path)
        pairs = read_jsonl(path)
    print("training pairs:", len(pairs))
    if len(pairs) != EXPECTED_PAIRS:
        raise SystemExit("expected " + str(EXPECTED_PAIRS) + " pairs, found " + str(len(pairs)))
    return pairs


def split_pairs(pairs: list) -> tuple:
    """The training pairs and the held-out pairs, split once with a fixed seed so every run matches."""
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    held_out = set(order[:VALIDATION_PAIRS])
    training = [pair for index, pair in enumerate(pairs) if index not in held_out]
    validation = [pair for index, pair in enumerate(pairs) if index in held_out]
    print("training pairs:", len(training), "| validation pairs:", len(validation), "| seed", SEED)
    return training, validation


def build_case_prompt(case: dict) -> str:
    """The benchmark's own prompt text for one case, built by her prompt module rather than copied here."""
    from blamebench.prompt import build_prompt
    return build_prompt(case["failing_test"], case["short_summary"], case["traceback"], case["candidates"])


def check_prompt_hash(cases: list) -> None:
    """Stop when the prompt has drifted, because a different question is not comparable."""
    digest = hashlib.sha256(build_case_prompt(cases[0]).encode("utf-8")).hexdigest()
    print("prompt hash of case 1:", digest)
    if digest != PROMPT_SHA256:
        raise SystemExit("the prompt no longer matches the benchmark's prompt, so this run would not be comparable")


def check_hub_access() -> None:
    """Checks the token and the account before any GPU time: a wrong namespace here costs a whole run."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is not set in this session, so the adapter could not be uploaded at the end. "
                         "Add it under Add-ons, Secrets, attach it to this notebook, and run the cell again.")
    from huggingface_hub import whoami
    try:
        account = whoami(token=token)["name"]
    except Exception as error:
        raise SystemExit("the HF_TOKEN was rejected: " + type(error).__name__ + " " + str(error)[:200])
    owner = ADAPTER_REPO_ID.split("/")[0]
    print("hugging face account:", account, "| adapter repo:", ADAPTER_REPO_ID)
    if account.lower() != owner.lower():
        raise SystemExit("the token belongs to " + account + " but this cell would push to " + ADAPTER_REPO_ID
                         + ", which it does not own. Set ADAPTER_REPO_ID to " + account + "/"
                         + ADAPTER_REPO_ID.split("/")[1] + " and run the cell again.")


# --- step 4: the tokenizer and the model's own chat template ----------------------------------

def load_tokenizer():
    """The model's own tokenizer, with a pad token and a left cut, because the candidates sit at the end."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # If a prompt ever runs past the limit, keep the end: the candidate functions matter more than the rules block.
    tokenizer.truncation_side = "left"
    return tokenizer


def ensure_chat_template(tokenizer) -> None:
    """LFM2.5 keeps its template in chat_template.jinja, so load that file when the tokenizer did not."""
    if tokenizer.chat_template:
        print("chat template: from the model repo, as the tokenizer loaded it")
        return
    from huggingface_hub import hf_hub_download
    template_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
    with open(template_path, encoding="utf-8") as handle:
        tokenizer.chat_template = handle.read()
    print("chat template: read from", template_path)


def chat_prompt(tokenizer, prompt: str) -> str:
    """The benchmark prompt inside the model's own chat template, with the answer turn opened."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_tokens(tokenizer, text: str) -> int:
    """How many tokens one already-templated prompt costs this tokenizer."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def resolve_sequence_cap(tokenizer, cases: list, pairs: list) -> int:
    """The Qwen run's 3072 unless this tokenizer needs more, and the longest prompt is always printed."""
    longest_eval = 0
    for case in cases:
        length = prompt_tokens(tokenizer, chat_prompt(tokenizer, build_case_prompt(case)))
        if length > longest_eval:
            longest_eval = length
    longest_pair = 0
    for pair in pairs:
        length = prompt_tokens(tokenizer, chat_prompt(tokenizer, pair["prompt"]))
        if length > longest_pair:
            longest_pair = length
    print("longest eval prompt:", longest_eval, "tokens | longest training prompt:", longest_pair, "tokens")
    if longest_eval <= MAX_SEQ_TOKENS and longest_pair <= MAX_SEQ_TOKENS:
        print("sequence cap:", MAX_SEQ_TOKENS, "tokens, the same as the Qwen run")
        return MAX_SEQ_TOKENS
    print("this tokenizer needs more room than the Qwen run's", MAX_SEQ_TOKENS, "tokens, so the cap is raised to",
          RAISED_SEQ_TOKENS, "and the report says so")
    return RAISED_SEQ_TOKENS


def quant_config() -> BitsAndBytesConfig:
    """4-bit weights in nf4 with a second round of quantisation, computed in fp16 because a T4 has no bf16."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model():
    """A fresh 4-bit copy of the base model, about 1.5 GiB of weights instead of about 5 GiB in fp16."""
    # 0 is cuda:0, and resolve_device has already stopped the run if there is no GPU to put it on.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config(),
        torch_dtype=torch.float16,
        device_map={"": 0},
        attn_implementation=ATTN_IMPLEMENTATION,
    )
    print("attention implementation in use:",
          getattr(model.config, "_attn_implementation", None) or getattr(model.config, "attn_implementation", "unknown"))
    model.eval()
    return model

# --- the reply parser and the scorer, the same ones the Qwen rows used ------------------------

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


def score_reply(reply: str, case: dict) -> tuple:
    """The parsed answer, its parse state and its score, from her scorer and the parser above."""
    from blamebench.score import score_answer
    answer = parse_answer(reply)
    status = parse_status(answer)
    score = score_answer(answer, case)
    # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
    score["valid_json"] = status == "answered"
    return answer, status, score

# --- step 5 and step 7: one scoring pass, used before and after training -----------------------

def generate(model, tokenizer, prompt: str, device: str, seq_cap: int) -> dict:
    """One greedy reply, one case at a time, plus whether the reply ran into the token cap."""
    # add_special_tokens is off because the chat template already opens with this model's BOS token.
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=seq_cap,
                       add_special_tokens=False).to(device)
    started = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
    seconds = time.time() - started
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    count = int(new_tokens.shape[0])
    hit_cap = count >= MAX_NEW_TOKENS
    del inputs, out
    return {"text": text, "hit_token_cap": hit_cap, "tokens": count, "seconds": round(seconds, 2),
            "tokens_per_second": round(count / seconds, 2) if seconds > 0 else 0.0}


def score_model(model, tokenizer, cases: list, answer_path: str, device: str, seq_cap: int, label: str) -> list:
    """Asks the model every case once, in order, and writes one record per case as it goes."""
    prompts = []
    for case in cases:
        prompts.append(chat_prompt(tokenizer, build_case_prompt(case)))
    rows = []
    started = time.time()
    with open(answer_path, "w", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            reply = generate(model, tokenizer, prompts[index], device, seq_cap)
            answer, status, score = score_reply(reply["text"], case)
            row = {"i": index, "case": case["module"] + "::" + case["function"], "answer": answer,
                   "parse": status, "score": score, "hit_token_cap": reply["hit_token_cap"],
                   "tokens": reply["tokens"], "seconds": reply["seconds"],
                   "tokens_per_second": reply["tokens_per_second"], "reply": reply["text"]}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                print("scored", index + 1, "of", len(cases), "in", label)
    print(label, "took", format((time.time() - started) / 60, ".1f"), "minutes")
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

def encode_pair(tokenizer, pair: dict, seq_cap: int) -> tuple:
    """One training example as token ids, plus whether its prompt had to be cut to fit the cap."""
    prompt_ids = tokenizer(chat_prompt(tokenizer, pair["prompt"]), add_special_tokens=False)["input_ids"]
    answer_text = json.dumps(pair["answer"], ensure_ascii=False) + tokenizer.eos_token
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    room = max(seq_cap - len(answer_ids), 0)
    cut = len(prompt_ids) > room
    if cut:
        prompt_ids = prompt_ids[len(prompt_ids) - room:] if room else []
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}, cut


def build_dataset(tokenizer, pairs: list, seq_cap: int) -> Dataset:
    """Every pair encoded, with the count of prompts that had to be cut printed beside it."""
    encoded = []
    cut = 0
    for pair in pairs:
        item, was_cut = encode_pair(tokenizer, pair, seq_cap)
        encoded.append(item)
        if was_cut:
            cut = cut + 1
    print("training prompts cut for length:", cut, "of", len(pairs))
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


def attention_targets(model) -> list:
    """The attention projections only: LFM2.5 has 8 attention layers, and its conv blocks also carry out_proj."""
    names = []
    for name, _module in model.named_modules():
        if name.endswith("self_attn.q_proj"):
            prefix = name[: -len("q_proj")]
            names.append(prefix + "q_proj")
            names.append(prefix + "k_proj")
            names.append(prefix + "v_proj")
            names.append(prefix + "out_proj")
    return names


def lora_config(model) -> LoraConfig:
    """Rank 16 on the attention projections of every attention layer, the Qwen run's settings."""
    targets = attention_targets(model)
    print("attention projections found:", len(targets), "in", len(targets) // 4, "attention layers")
    if not targets:
        raise SystemExit("no attention projections were found, so there is nothing to train; "
                         "this model's attention module is not named self_attn")
    return LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                      task_type="CAUSAL_LM", target_modules=targets)


def prepare_tuned_model():
    """A fresh 4-bit copy of the base model with the LoRA attached and the cache off for training."""
    model = load_model()
    model = prepare_model_for_kbit_training(model)
    tuned_model = get_peft_model(model, lora_config(model))
    # Checkpointing trades a second forward pass for the stored activations, which is the trade this T4 needs.
    tuned_model.gradient_checkpointing_enable()
    # Checkpointing and the key/value cache cannot both be on while the weights are being updated.
    tuned_model.config.use_cache = False
    tuned_model.print_trainable_parameters()
    return tuned_model


def training_args(output_dir: str, steps: int) -> TrainingArguments:
    """The Qwen run's optimiser settings, with a step cap only for the preflight."""
    if steps > 0:
        return TrainingArguments(output_dir=output_dir, max_steps=steps, per_device_train_batch_size=BATCH_SIZE,
                                 gradient_accumulation_steps=1, learning_rate=LEARNING_RATE, logging_steps=1,
                                 save_strategy="no", fp16=True, report_to="none", seed=SEED)
    return TrainingArguments(output_dir=output_dir, num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_SIZE,
                             gradient_accumulation_steps=GRAD_ACCUM, learning_rate=LEARNING_RATE, logging_steps=10,
                             save_strategy="no", fp16=True, report_to="none", seed=SEED)


def sequence_loss(logits, labels, chunk: int = 512) -> tuple:
    """Cross-entropy summed over the answer tokens, in slices, so one long sequence cannot exhaust the card."""
    total = 0.0
    counted = 0
    start = 0
    while start < logits.shape[1]:
        stop = min(start + chunk, logits.shape[1])
        piece = logits[:, start:stop, :].float()
        targets = labels[:, start:stop]
        total = total + float(torch.nn.functional.cross_entropy(piece.reshape(-1, piece.size(-1)),
                                                               targets.reshape(-1), ignore_index=-100,
                                                               reduction="sum"))
        counted = counted + int((targets != -100).sum())
        start = stop
    return total, counted


def validation_loss(model, tokenizer, pairs: list, seq_cap: int) -> float:
    """The held-out loss: mean cross-entropy per answer token over the validation pairs, without gradients."""
    collator = PadCollator(tokenizer.pad_token_id)
    was_training = model.training
    model.eval()
    total = 0.0
    counted = 0
    with torch.no_grad():
        for pair in pairs:
            item, _cut = encode_pair(tokenizer, pair, seq_cap)
            batch = collator([item])
            logits = model(input_ids=batch["input_ids"].to(model.device),
                           attention_mask=batch["attention_mask"].to(model.device)).logits
            loss, tokens = sequence_loss(logits[:, :-1, :], batch["labels"][:, 1:].to(model.device))
            total = total + loss
            counted = counted + tokens
            del logits
    if was_training:
        model.train()
    free_gpu()
    if not counted:
        return float("nan")
    return total / counted


def mean_of(values: list) -> float:
    """The average of these numbers, or nan when the list is empty."""
    if not values:
        return float("nan")
    return sum(values) / len(values)


def append_training_row(path: str, epoch: int, train_loss: float, held_out_loss: float, learning_rate: float,
                        seconds: float) -> None:
    """Add one epoch to the training log, writing the header when the file does not exist yet."""
    fresh = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as handle:
        if fresh:
            handle.write("epoch,train_loss,validation_loss,learning_rate,elapsed_seconds\n")
        handle.write(str(epoch) + "," + format(train_loss, ".4f") + "," + format(held_out_loss, ".4f") + ","
                     + format(learning_rate, ".8f") + "," + format(seconds, ".1f") + "\n")


class EpochLog(TrainerCallback):
    """One log row per epoch and two held-out replies, so a run shows whether it is learning the task."""

    def __init__(self, model, tokenizer, validation: list, seq_cap: int, log_path: str, started: float) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.validation = validation
        self.seq_cap = seq_cap
        self.log_path = log_path
        self.started = started
        self.seen = 0

    def on_epoch_end(self, args, state, control, **kwargs) -> None:
        rows = state.log_history[self.seen:]
        self.seen = len(state.log_history)
        losses = [row["loss"] for row in rows if "loss" in row]
        rates = [row["learning_rate"] for row in rows if row.get("learning_rate")]
        epoch = int(round(state.epoch))
        train_loss = mean_of(losses)
        held_out = validation_loss(self.model, self.tokenizer, self.validation, self.seq_cap)
        seconds = time.time() - self.started
        append_training_row(self.log_path, epoch, train_loss, held_out,
                            rates[-1] if rates else args.learning_rate, seconds)
        print("epoch", epoch, "| train loss", format(train_loss, ".4f"), "| validation loss",
              format(held_out, ".4f"), "| lr", format(rates[-1] if rates else args.learning_rate, ".3g"),
              "|", format(seconds, ".1f"), "seconds")
        show_held_out_replies(self.model, self.tokenizer, self.validation, self.seq_cap, epoch)


def show_held_out_replies(model, tokenizer, pairs: list, seq_cap: int, epoch: int) -> None:
    """Two held-out pairs answered in full, beside what the right answer was, printed once per epoch."""
    was_training = model.training
    model.eval()
    for index, pair in enumerate(pairs[:DIAGNOSTIC_PAIRS]):
        reply = generate(model, tokenizer, chat_prompt(tokenizer, pair["prompt"]), str(model.device), seq_cap)
        print("epoch", epoch, "| held-out pair", index + 1, "of", DIAGNOSTIC_PAIRS)
        print("  expected:", json.dumps(pair["answer"], sort_keys=True)[:400])
        print("  actual:  ", reply["text"].strip()[:400].replace("\n", " "))
    if was_training:
        model.train()
    free_gpu()


def print_training_log(path: str) -> None:
    """The epoch log as it was written, so the notebook shows it without opening the file."""
    if not os.path.exists(path):
        print("no training log at", path)
        return
    print("training log:", path)
    with open(path, encoding="utf-8") as handle:
        print(handle.read().strip())


def training_rows(path: str) -> list:
    """The training log's rows as dicts, one per epoch."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def print_loss_trend(path: str) -> None:
    """The first and the last epoch's losses on one line, so an overfitting trend is obvious."""
    rows = training_rows(path)
    if len(rows) < 2:
        print("the training log has", len(rows), "epoch rows, so there is no first-to-last trend to show")
        return
    print("held-out loss: first epoch", rows[0]["validation_loss"], "| last epoch", rows[-1]["validation_loss"],
          "| train loss: first epoch", rows[0]["train_loss"], "| last epoch", rows[-1]["train_loss"])


def train_adapter(tokenizer, pairs: list, seq_cap: int):
    """Trains the LoRA on the training split, with a held-out loss and two held-out replies every epoch."""
    training_pairs, validation_pairs = split_pairs(pairs)
    tuned_model = prepare_tuned_model()
    dataset = build_dataset(tokenizer, training_pairs, seq_cap)
    adapter_dir = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    log_path = os.path.join(WORK_DIR, TRAINING_LOG_NAME)
    args = training_args(adapter_dir, 0)
    started = time.time()
    trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset,
                      data_collator=PadCollator(tokenizer.pad_token_id),
                      callbacks=[EpochLog(tuned_model, tokenizer, validation_pairs, seq_cap, log_path, started)])
    trainer.train()
    print("training took", format((time.time() - started) / 60, ".1f"), "minutes")
    tuned_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print("adapter written to", adapter_dir, sorted(os.listdir(adapter_dir)))
    tuned_model.eval()
    return tuned_model


def upload_adapter(tuned_model) -> bool:
    """Uploads the trained adapter to the Hub and says whether it landed, so a closed session cannot lose it."""
    adapter_dir = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        print("ADAPTER NOT UPLOADED: HF_TOKEN is not set, so the adapter stays in", adapter_dir)
        return False
    try:
        tuned_model.push_to_hub(ADAPTER_REPO_ID, token=token)
    except Exception as error:
        print("ADAPTER NOT UPLOADED:", type(error).__name__, str(error)[:300])
        print("the weights are only in", adapter_dir, "and they go when this session closes")
        return False
    print("adapter uploaded to https://huggingface.co/" + ADAPTER_REPO_ID)
    return True

# --- the preflight: one step and one reply before the night starts ----------------------------

def free_gpu() -> None:
    """Drop whatever the last step held, so the next model has the card to itself."""
    gc.collect()
    torch.cuda.empty_cache()


def longest_pairs(pairs: list, count: int) -> list:
    """The pairs with the most characters in their prompt, which are the worst case for memory."""
    lengths = []
    for index, pair in enumerate(pairs):
        lengths.append((len(pair["prompt"]), index))
    lengths.sort(reverse=True)
    longest = []
    for _length, index in lengths[:count]:
        longest.append(pairs[index])
    return longest


def run_preflight(tokenizer, cases: list, pairs: list, device: str, seq_cap: int) -> bool:
    """One training step on the longest pairs and one real reply, so a broken night fails in minutes."""
    print("preflight: one training step and one reply")
    worst_case = longest_pairs(pairs, PREFLIGHT_PAIRS)
    print("preflight: the", len(worst_case), "longest training prompts, not the first ones")
    tuned_model = None
    try:
        tuned_model = prepare_tuned_model()
        dataset = build_dataset(tokenizer, worst_case, seq_cap)
        args = training_args(os.path.join(WORK_DIR, "preflight"), 1)
        trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset,
                          data_collator=PadCollator(tokenizer.pad_token_id))
        trainer.train()
        print("preflight: one training step finished")
        reply = generate(tuned_model, tokenizer, chat_prompt(tokenizer, build_case_prompt(cases[0])),
                         device, seq_cap)
        answer, status, _score = score_reply(reply["text"], cases[0])
        print("preflight: one reply,", reply["tokens"], "tokens, parse state", status,
              "|", reply["text"].strip()[:160].replace("\n", " "))
        if not answer:
            print("preflight note: the reply carried no answer object, which is expected before training")
    # A preflight has to catch every failure, because its one job is to name what would break the night.
    except Exception as error:
        print("PREFLIGHT FAILED:", type(error).__name__, str(error)[:600])
        print_gpu_memory("at the failure")
        return False
    finally:
        del tuned_model
        free_gpu()
    print("PREFLIGHT PASSED: training and generation both work in this session")
    return True

# --- step 8: the numbers, in the same shapes the Qwen rows use --------------------------------

def count_status(rows: list, status: str) -> int:
    """How many rows ended in one parse state: answered, missing_keys or no_json."""
    return sum(1 for row in rows if row.get("parse") == status)


def answered_rows(rows: list) -> list:
    """Only the rows whose reply was a complete five-key answer, which are the only ones scored."""
    return [row for row in rows if row.get("parse") == "answered"]


def rate(rows: list, key: str) -> float:
    """How many rows in this set carry one score flag, or zero when the set is empty."""
    if not rows:
        return 0.0
    return round(sum(1 for row in rows if row["score"].get(key)) / len(rows), 4)


def interval(rows: list, key: str) -> str:
    """The 95 percent Wilson interval for one score flag over this set."""
    total = len(rows)
    if not total:
        return "n/a"
    hits = sum(1 for row in rows if row["score"].get(key))
    z = 1.96
    p = hits / total
    spread = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / spread
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / spread
    # A bound is never below 0 or above 1, and a small negative here would print as -0.0000.
    lower = max(0.0, centre - half)
    upper = min(1.0, centre + half)
    return "[" + format(lower, ".4f") + ", " + format(upper, ".4f") + "]"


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


def row_line(label: str, rows: list) -> str:
    """One table row: the parse numbers first, then every accuracy column with its interval."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    return ("| " + label + " | " + str(asked) + " | " + str(answered) + " | " + format(parse_rate, ".4f")
            + " | " + str(cap_hits) + " | " + str(count_status(rows, "no_json"))
            + " | " + str(count_status(rows, "missing_keys")) + " | " + metric_cells(rows) + " |")


def copied_qwen_line(copied: dict) -> str:
    """One Qwen row exactly as comparison.md carries it, so the table is not a re-measurement of it."""
    return ("| " + copied["label"] + " | " + str(copied["asked"]) + " | " + str(copied["answered"]) + " | "
            + format(copied["answered"] / copied["asked"], ".4f") + " | " + str(copied["cap_hits"]) + " | "
            + str(copied["no_json"]) + " | " + str(copied["missing_keys"]) + " | "
            + " | ".join([copied["function"], copied["line"], copied["quote"], copied["category"],
                          copied["valid_json"]]) + " |")


def paired_rows(rows_a: list, rows_b: list) -> tuple:
    """The two runs' rows over only the cases both of them answered, joined by position."""
    # Cases are joined by their position in the eval file, never by name: one function carries several
    # injected bugs, so 162 cases share only 60 module-and-function names.
    answered_a = {}
    for row in answered_rows(rows_a):
        answered_a[row["i"]] = row
    answered_b = {}
    for row in answered_rows(rows_b):
        answered_b[row["i"]] = row
    common = []
    for index in answered_a:
        if index in answered_b:
            common.append(index)
    common.sort()
    first = []
    second = []
    for index in common:
        first.append(answered_a[index])
        second.append(answered_b[index])
    return first, second


def timing_summary(rows: list) -> tuple:
    """The median tokens a second and the median reply time of one run, or zeros when nothing was timed."""
    speeds = []
    seconds = []
    for row in rows:
        if row.get("tokens", 0) > 0:
            speeds.append(row["tokens_per_second"])
            seconds.append(row["seconds"])
    if not speeds:
        return 0.0, 0.0
    speeds.sort()
    seconds.sort()
    return round(speeds[len(speeds) // 2], 2), round(seconds[len(seconds) // 2], 1)

# --- step 9: the report, saved and printed -----------------------------------------------------

def write_report(untuned: list, tuned: list, pair_count: int, seq_cap: int, adapter_uploaded: bool) -> str:
    """Writes the four-row table, the paired tables and the caveats, and returns the path."""
    untuned_paired, tuned_paired = paired_rows(untuned, tuned)
    speed_untuned, seconds_untuned = timing_summary(untuned)
    speed_tuned, seconds_tuned = timing_summary(tuned)
    lines = []
    lines.append("# Phase 5: LFM2.5-2.6B before and after a LoRA adapter")
    lines.append("")
    lines.append("Model " + MODEL_ID + ", scored on " + date.today().isoformat() + ". LoRA r=" + str(LORA_R)
                 + ", alpha=" + str(LORA_ALPHA) + ", " + str(EPOCHS) + " epochs over " + str(pair_count)
                 + " training pairs with " + str(VALIDATION_PAIRS) + " held out for the validation loss, on the "
                 "attention projections only. Greedy decoding, "
                 + str(MAX_NEW_TOKENS) + " new tokens, " + str(seq_cap) + " token sequences, the model's own "
                 "chat template on both passes, the benchmark's own prompt and scorer for both.")
    lines.append("")
    lines.append("Every case the model was asked, with the parse numbers beside the accuracy columns:")
    lines.append("")
    lines.append(TABLE_HEADER)
    lines.append(TABLE_RULE)
    lines.append(copied_qwen_line(QWEN_UNTUNED))
    lines.append(copied_qwen_line(QWEN_ADAPTER))
    lines.append(row_line(MODEL_LABEL, untuned))
    lines.append(row_line(ADAPTER_LABEL, tuned))
    lines.append("")
    lines.append("Which cases each row rests on: the two Qwen rows are copied from comparison.md and were not "
                 "re-run here, so they rest on the " + str(QWEN_UNTUNED["answered"]) + " and "
                 + str(QWEN_ADAPTER["answered"]) + " cases Qwen answered out of 162. The two LFM2.5 rows rest on "
                 + str(count_status(untuned, "answered")) + " and " + str(count_status(tuned, "answered"))
                 + " cases answered out of 162, measured in this session.")
    lines.append("")
    lines.append("Cases both LFM2.5 runs answered: " + str(len(untuned_paired)) + " of " + str(len(untuned)) + ".")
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
                 "It is a stricter measure than right line number and always lower.")
    lines.append("")
    lines.append("## The two pairs, side by side")
    lines.append("")
    lines.append("| pair | cases | top-1 function before | top-1 function after |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| Qwen2.5-1.5B-Instruct, before and after its adapter (from comparison.md) | "
                 + str(QWEN_PAIRED_CASES) + " | " + QWEN_PAIRED_UNTUNED + " | " + QWEN_PAIRED_ADAPTER + " |")
    lines.append("| LFM2.5-2.6B, before and after this adapter (this run) | " + str(len(untuned_paired)) + " | "
                 + format(rate(untuned_paired, "function_correct"), ".4f") + " " + interval(untuned_paired,
                                                                                            "function_correct")
                 + " | " + format(rate(tuned_paired, "function_correct"), ".4f") + " "
                 + interval(tuned_paired, "function_correct") + " |")
    lines.append("")
    lines.append("The training effect is the second row of each pair: the adapter row minus the untuned row on the "
                 "same cases. The two pairs are not compared with each other, because they rest on different "
                 "cases: Qwen's per-case answers are not in the repo, only its totals, so there is no shared "
                 "case set to pair across the two models. The reply budgets also differ: the Qwen rows used "
                 "320 new tokens, the LFM2.5 rows use " + str(MAX_NEW_TOKENS) + ", because LFM2.5 opens every "
                 "answer with a think block.")
    lines.append("")
    lines.append("## Speed, as this session measured it")
    lines.append("")
    lines.append("| run | median tokens a second | median seconds a reply | cases timed |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| " + MODEL_LABEL + " | " + format(speed_untuned, ".2f") + " | "
                 + format(seconds_untuned, ".1f") + " | " + str(len(untuned)) + " |")
    lines.append("| " + ADAPTER_LABEL + " | " + format(speed_tuned, ".2f") + " | "
                 + format(seconds_tuned, ".1f") + " | " + str(len(tuned)) + " |")
    lines.append("")
    lines.append("These are 4-bit weights in transformers on one T4, not the GGUF rows: a GGUF Q4_K_M row from "
                 "the GGUF cell on feature/lfm2-gguf-rows is a different quantisation on a different runtime "
                 "and stays reference only, exactly like the Gemini row.")
    lines.append("")
    lines.append("## What this does and does not show")
    lines.append("")
    lines.append("- The training effect is the paired table above. Run a paired exact test on per-case "
                 "correctness before calling the gain significant; Wilson intervals describe one row, not a "
                 "difference between rows.")
    lines.append("- LFM2.5 has 30 layers and 8 of them are attention layers, so this adapter touches fewer modules "
                 "than Qwen's did. Same settings, different architecture: the trainable parameter count printed "
                 "above is the honest comparison, not the rank.")
    lines.append("- LFM2.5 writes a think block before its answer, and the chat template opens that block for it. "
                 "The training pairs carry no reasoning, so the adapter is also taught to answer straight after "
                 "the think tag. The cap hits column says whether " + str(MAX_NEW_TOKENS) + " tokens was enough "
                 "for the untuned pass; if that number is large, raise MAX_NEW_TOKENS and rerun, and nothing "
                 "else changes.")
    lines.append("- Attention ran on " + ATTN_IMPLEMENTATION + ", because a T4 cannot run flash attention, and the "
                 "conv blocks ran " + conv_kernel_state() + ". Both are the model's own layers rather than the "
                 "adapter's: the LoRA touches the attention projections only.")
    lines.append("- The eval cases are injected bugs from four repos, with the module already given. A row here "
                 "does not say the model can search a repository or fix anything.")
    lines.append("- Liquid AI's model card recommends LFM2.5 for agentic workloads, tool use, data extraction and "
                 "RAG, and says it is not recommended for agentic coding or knowledge-heavy tasks. The row "
                 "measures what it measures; read it beside that caveat.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- " + UNTUNED_NAME + ": one record per case before training, with the reply and its timings.")
    lines.append("- " + TUNED_NAME + ": one record per case after training, the same shape.")
    if adapter_uploaded:
        lines.append("- the adapter is on the Hub at https://huggingface.co/" + ADAPTER_REPO_ID
                     + ", with a copy in " + ADAPTER_DIR_NAME + "/.")
    else:
        lines.append("- the adapter was NOT uploaded, so it exists only in " + ADAPTER_DIR_NAME + "/ in this "
                     "session and is lost when the session closes.")
    lines.append("- " + TRAINING_LOG_NAME + ": one row per epoch, with the train loss, the held-out loss, the "
                 "learning rate and the seconds so far.")
    lines.append("")
    path = os.path.join(WORK_DIR, REPORT_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path

# --- one entry point --------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("Phase 5, cell D: LFM2.5-2.6B before and after a LoRA adapter")
    print("measures: top-1 function, right line number, quote copied exactly, cause category, valid JSON,")
    print("          with parse rate and cap hits beside them, each accuracy column with a 95% interval")
    print("does not measure: any other model's training effect, tool use, repo-wide search")
    print("=" * 78)
    print("model:", MODEL_ID)
    print("step 1: the environment")
    check_environment()
    print("step 2: the device")
    device = resolve_device()
    set_seeds()
    print("step 3: the harness, the cases and the pairs")
    clone_harness()
    cases = load_eval_cases()
    check_prompt_hash(cases)
    pairs = load_pairs()
    print("step 4: the tokenizer and the chat template")
    tokenizer = load_tokenizer()
    ensure_chat_template(tokenizer)
    seq_cap = resolve_sequence_cap(tokenizer, cases, pairs)
    check_hub_access()
    print("step 5: the preflight")
    passed = run_preflight(tokenizer, cases, pairs, device, seq_cap)
    if not passed:
        raise SystemExit("the preflight failed, so the full run was not started: read the failure above")
    if PREFLIGHT_ONLY:
        print("PREFLIGHT_ONLY is True, so the cell stops here")
        return
    print("step 6: scoring the untuned model on", len(cases), "cases")
    model = load_model()
    print_gpu_memory("after loading")
    untuned = score_model(model, tokenizer, cases, os.path.join(WORK_DIR, UNTUNED_NAME), device, seq_cap,
                          "untuned")
    # The untuned model is finished with, and the adapter needs the memory it was holding.
    del model
    free_gpu()
    print_gpu_memory("after the untuned pass")
    print("step 7: splitting", len(pairs), "pairs and training the LoRA")
    set_seeds()
    tuned_model = train_adapter(tokenizer, pairs, seq_cap)
    print_training_log(os.path.join(WORK_DIR, TRAINING_LOG_NAME))
    print_loss_trend(os.path.join(WORK_DIR, TRAINING_LOG_NAME))
    adapter_uploaded = upload_adapter(tuned_model)
    print_gpu_memory("after training")
    print("step 8: scoring the adapter on the same", len(cases), "cases")
    tuned = score_model(tuned_model, tokenizer, cases, os.path.join(WORK_DIR, TUNED_NAME), device, seq_cap,
                        "adapter")
    print("step 9: writing", REPORT_NAME)
    path = write_report(untuned, tuned, len(pairs) - VALIDATION_PAIRS, seq_cap, adapter_uploaded)
    print("")
    print(open(path, encoding="utf-8").read())
    print("wrote", path, "and the two answer files")
    if not adapter_uploaded:
        print("READ THIS: the adapter was not uploaded. Download " + os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
              + " before this session closes, or the trained weights are gone.")
    print("step 10: freeing the GPU")
    del tuned_model
    free_gpu()
    print_gpu_memory("after the run")


if __name__ == "__main__":
    main()
