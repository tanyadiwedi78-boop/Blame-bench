# Blame-bench Phase 5, cell D v3, Colab edition: LFM2.5-2.6B before and after a rank 8 LoRA adapter.
# This is phase5/kaggle_cell_lfm2_lora_v3.py moved to Google Colab: the data is read from a Google Drive
# folder, every output is written back to it, and a checkpoint on Drive lets a cut session carry on. The
# model, the prompt, the hyperparameters, the scoring and the answer schema are untouched.
# v3 changes two things and nothing else: the answer budget now covers a think block plus the JSON, and both
# arms are scored on the same fixed 40 of the 162 eval cases, so one session can hold both passes and training.
# Nothing is uploaded to Hugging Face unless PUSH_TO_HUB below is set to True.
# Two log lines look like errors and are not: the causal-conv1d fallback is the same maths in plain PyTorch,
# and flash attention is impossible on a T4, which is why attention is pinned to sdpa.

import csv
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import date
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any, Dict, List, Optional, Tuple

# --- the model, the files, the caps ---

MODEL_ID = "LiquidAI/LFM2.5-2.6B"
MODEL_LABEL = "LFM2.5-2.6B (untuned, 4-bit)"
ADAPTER_LABEL = "LFM2.5-2.6B + LoRA rank 8 adapter"
# The one folder that matters: her two data files are read from here and every output is written back here.
DRIVE_MOUNT = "/content/drive"
DRIVE_DIR = "/content/drive/MyDrive/blamebench-phase5"
WORK_DIR = DRIVE_DIR
# The two input files, by the names they must have inside that folder.
PAIRS_NAME = "pairs.jsonl"
EVAL_NAME = "eval_own.jsonl"
REPORT_NAME = "comparison_lfm_lora.md"
UNTUNED_NAME = "answers_untuned_lfm25.jsonl"
TUNED_NAME = "answers_tuned_lfm25.jsonl"
ADAPTER_DIR_NAME = "blamebench-lora-lfm25-rank8"

# The one switch for publication. False means the adapter stays in the session folder and nothing leaves Kaggle.
PUSH_TO_HUB = False
# The clone and the preflight stay on the session disk: both are rebuilt every session and neither belongs in
# Drive.
PREFLIGHT_DIR = "/content/blamebench-preflight"
# Where the adapter and the trainer state are saved during training, on Drive, so a cut session can resume.
CHECKPOINT_DIR = os.path.join(WORK_DIR, "checkpoints")
# Used only when PUSH_TO_HUB is True. The account must be the one the HF_TOKEN belongs to.
ADAPTER_REPO_ID = "Tanya0706/blamebench-lora-lfm25-rank8"

# LFM2.5 needs transformers 5 or newer. On 4.x the config loads but drops rope_parameters,
# so position encoding falls back to 1e6 instead of 1e7 with no error.
MIN_TRANSFORMERS_MAJOR = 5
MIN_TRANSFORMERS_MINOR = 0
# A T4 is Turing, so flash attention is impossible and sdpa is the fastest attention path it has.
ATTN_IMPLEMENTATION = "sdpa"
# The sequence cap is the prompt budget while scoring and the whole prompt-plus-answer budget for a training
# pair. 2048 is down from the Qwen run's 3072, which shortens both passes; it is raised once, to 4096, if a
# prompt needs more room, and the longest prompt is always printed.
MAX_SEQ_TOKENS = 2048
RAISED_SEQ_TOKENS = 4096
# LFM2.5 opens every answer with a think block and only then writes the five-key JSON. At 1024 the untuned pass
# hit the cap on all 162 cases and 156 replies carried no JSON at all, so the budget is doubled here: 2048 leaves
# room for a long think block plus a JSON of a few hundred tokens.
MAX_NEW_TOKENS = 2048
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
# Rank 8 only in this cell. The 32 arm is a separate run and is not built here.
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
EXPECTED_CASES = 162
EXPECTED_PAIRS = 614
# Both arms are scored on this many cases, the same ones on every run. 40 is a quarter of the eval set and keeps
# two scoring passes plus training inside one session. Set SCORED_CASES to EXPECTED_CASES to score all 162.
SCORED_CASES = 40
# The subset is drawn by a seeded shuffle, so it is fixed and named in the report rather than picked by hand.
SUBSET_SEED = 2027
# One seed for the pair split and for training, so a rerun gives the same adapter and the same numbers.
SEED = 42
VALIDATION_PAIRS = 60
# A free Colab session can end without warning, so the adapter and the trainer state go to Drive every this
# many steps. The run is about 138 steps, so a cut session loses at most a seventh of the training.
CHECKPOINT_STEPS = 20
# Two are kept, so the newest is never the one being written when a session dies mid-save.
CHECKPOINTS_KEPT = 2

TRAINING_LOG_NAME = "training_log.csv"
STEP_LOG_NAME = "training_steps.csv"
CURVE_PNG_NAME = "training_curves.png"
METRICS_CSV_NAME = "measurements.csv"
METRICS_MD_NAME = "measurements.md"

# One held-out pair answered in full at the end of every epoch, so the log shows the replies moving.
SAMPLE_OUTPUTS = 1
# The preflight is one training step and one reply on a tiny slice, so a broken session fails in minutes.
PREFLIGHT_PAIRS = 8
PREFLIGHT_ONLY = False
PACKAGES_TO_CHECK = ["bitsandbytes", "peft", "datasets", "accelerate", "huggingface_hub"]
# The allocator setting that keeps a T4 from failing on a fragmented block at the end of a long run.
ALLOCATOR_SETTING = "expandable_segments:True"

# One table shape for all four rows, the same shape the Qwen cell wrote.
TABLE_HEADER = ("| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys "
                "| top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
TABLE_RULE = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"

# The prompt the benchmark itself sends. If this hash moves, the cell is asking a different question.
PROMPT_SHA256 = "f86082d55084f98f416312f8c38bc1b2b48969d097e247b092a5b347fb3cafb0"
# The harness this cell reuses, cloned from the branch the cell itself lives on.
REPO_URL = "https://github.com/tanyadiwedi78-boop/Blame-bench.git"
# If this branch is deleted after merging, repoint this constant first: main has no pairs.jsonl.
REPO_BRANCH = "feature/lfm-colab-drive"
HARNESS_DIR = "/content/blame-bench"
# The GPU this session actually got, filled in by resolve_device and printed in the report.
DEVICE_NAME = ""

# The five keys the answer contract requires. A reply missing any of them is not an answer.
REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")

# --- step 0: the Drive folder, before anything is written ---


def mount_drive() -> None:
    """Mounts Google Drive, because her data is read from it and every output is written back to it."""
    if os.path.isdir(DRIVE_DIR):
        say("drive folder already reachable, so nothing is mounted: " + DRIVE_DIR)
        return
    try:
        from google.colab import drive
    except ImportError:
        raise SystemExit("this cell is written for Google Colab: it mounts Drive at " + DRIVE_MOUNT
                         + " and reads and writes " + DRIVE_DIR + ", which is not reachable here")
    drive.mount(DRIVE_MOUNT)
    os.makedirs(DRIVE_DIR, exist_ok=True)
    say("drive folder ready: " + DRIVE_DIR)


def drive_file(name: str) -> str:
    """The full path of one file in the Drive folder, or an empty string when the file is not there."""
    path = os.path.join(DRIVE_DIR, name)
    if os.path.isfile(path):
        return path
    return ""


def copy_to_drive(source: str, name: str) -> None:
    """Puts one copy of a file in the Drive folder, so the next session finds it there."""
    target = os.path.join(DRIVE_DIR, name)
    shutil.copyfile(source, target)
    say("saved to the drive folder: " + target)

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

# --- step 1: the environment, before the libraries that depend on it ---

def say(message: str = "") -> None:
    """Every line this cell prints goes through here, flushed at once, so a kill cannot swallow the log."""
    print(message, flush=True)


def set_allocator_settings() -> None:
    """Set before torch touches the GPU: one growing block instead of many fixed ones, which a long run needs."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOCATOR_SETTING)
    say("allocator setting: " + ALLOCATOR_SETTING)


def install_missing_packages() -> None:
    """Install anything the Kaggle image is missing, which has to happen before the imports below."""
    for name in PACKAGES_TO_CHECK:
        try:
            package_version(name)
        except PackageNotFoundError:
            say("installing " + name)
            code = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", name])
            if code != 0:
                raise SystemExit("pip could not install " + name + "; turn Internet on and run this cell again")


def transformers_is_new_enough() -> bool:
    """Whether the installed transformers knows the lfm2 architecture, which is the whole run's floor."""
    try:
        installed = package_version("transformers")
    except PackageNotFoundError:
        installed = ""
    say("transformers installed: " + (installed if installed else "none"))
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
    say("installing " + wanted + " because LFM2.5 needs transformers 5 or newer")
    code = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", wanted])
    if code != 0:
        raise SystemExit("pip could not install " + wanted + "; turn Internet on and run this cell again")
    if not transformers_is_new_enough():
        raise SystemExit("transformers is still older than " + wanted + " after the install; in Colab open "
                         "Runtime, Restart session, then run this cell again")


def install_causal_conv1d() -> None:
    """Try the fast conv kernel once, and carry on when it does not build, because it is speed and not accuracy."""
    try:
        module = importlib.import_module("causal_conv1d")
        say("causal-conv1d already installed: " + str(getattr(module, "__version__", "unknown")))
        return
    except Exception:
        say("causal-conv1d is not installed, so it is installed now, before the model loads")
    command = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "causal-conv1d>=1.4.0"]
    say("$ " + " ".join(command))
    code = subprocess.call(command)
    if code != 0:
        say("causal-conv1d did not build in this image; the conv blocks will run in plain PyTorch, same maths, "
            "slower, and the run continues")
        return
    try:
        module = importlib.import_module("causal_conv1d")
        say("causal-conv1d installed: " + str(getattr(module, "__version__", "unknown")))
    except Exception as error:
        say("causal-conv1d installed but will not import: " + type(error).__name__ + " "
            + str(error)[:200] + "; the conv blocks will run in plain PyTorch")


def conv_kernel_state() -> str:
    """Which conv kernel this session actually has, printed before and after the model loads."""
    try:
        module = importlib.import_module("causal_conv1d")
        version = getattr(module, "__version__", "unknown")
        return "the causal-conv1d kernel, version " + str(version)
    except Exception:
        return "plain PyTorch, because causal-conv1d is not importable (the log line is this fallback)"


def check_environment() -> None:
    """What this run will actually use, printed before anything loads."""
    say("torch " + torch.__version__ + " | built for cuda " + str(torch.version.cuda))
    say("transformers " + transformers.__version__)
    say("bitsandbytes " + package_version("bitsandbytes"))
    say("peft " + package_version("peft"))
    say("datasets " + package_version("datasets"))
    say("attention: " + ATTN_IMPLEMENTATION + " | conv blocks: " + conv_kernel_state())


# Called here as well as inside main, because the imports below need the packages to be there already.
set_allocator_settings()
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
    say("seed: " + str(SEED) + " | the same seed gives the same split and the same order; the 4-bit kernels can "
        "still differ in the last bits, so read a rerun as reproducible to within rounding")


# --- step 2: the device, decided once ---

def print_gpu_memory(label: str) -> None:
    """Free and total GPU memory in GiB, so the run says how close it came to the card's limit."""
    free, total = torch.cuda.mem_get_info()
    say(label + ": free " + format(free / 1024 ** 3, ".2f") + " GiB of " + format(total / 1024 ** 3, ".2f") + " GiB")


def peak_memory_gib() -> float:
    """The highest the card has been since the last reset, which is the number a kill is judged by."""
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)


def reset_peak_memory() -> None:
    """Start a fresh peak measurement, so one phase's number is not carried into the next."""
    torch.cuda.reset_peak_memory_stats()


def resolve_device() -> str:
    """The one device this cell runs on, or a stop: on CPU this would half-run for hours and never finish."""
    if not torch.cuda.is_available():
        raise SystemExit("no GPU in this session: in Colab open Runtime, Change runtime type, choose T4 GPU "
                         "under Hardware accelerator, save, and run this cell again")
    global DEVICE_NAME
    DEVICE_NAME = torch.cuda.get_device_name(0)
    say("device: cuda, " + DEVICE_NAME)
    print_gpu_memory("before loading")
    return "cuda"


# --- step 3: the harness, the cases and the pairs ---


def run_command(command: List[str]) -> int:
    """Run one command with its output shown, and return its exit code."""
    say("$ " + " ".join(command))
    return subprocess.call(command)


def clone_harness() -> None:
    """Clone the repo this cell was written on, so the cell imports her code instead of copying it."""
    if os.path.isdir(os.path.join(HARNESS_DIR, "blamebench")):
        say("harness already at " + HARNESS_DIR)
    else:
        code = run_command(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, HARNESS_DIR])
        if code != 0:
            say("branch " + REPO_BRANCH + " is not there any more, so the default branch is used instead")
            code = run_command(["git", "clone", "--depth", "1", REPO_URL, HARNESS_DIR])
        if code != 0:
            raise SystemExit("git could not clone the harness: turn Internet on and rerun")
    sys.path.insert(0, HARNESS_DIR)
    import blamebench
    say("harness imported from " + blamebench.__file__)


def write_jsonl(rows: List[Dict[str, Any]], path: str) -> None:
    """Every dict on its own line, which is the shape both data files use."""
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Every non-empty line of a .jsonl file as one dict, in file order."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rebuild_eval_split() -> List[Dict[str, Any]]:
    """The eval half of the same split the Qwen run used: seed 42, split by function, 20 percent held out."""
    from pathlib import Path
    from blamebench.cases import read_cases, split_cases
    cases_path = Path(HARNESS_DIR) / "cases" / "cases_own_repos.jsonl"
    all_cases = read_cases(cases_path)
    say("cases in the repo: " + str(len(all_cases)))
    _training, held_out = split_cases(all_cases, 42, 0.8)
    return held_out


def load_eval_cases() -> List[Dict[str, Any]]:
    """The 162 eval cases from the Drive folder; when the file is not there, the split is rebuilt from the repo."""
    path = drive_file(EVAL_NAME)
    if path:
        say("eval cases from the drive folder: " + path)
        cases = read_jsonl(path)
    else:
        say(EVAL_NAME + " is not in " + DRIVE_DIR + ", so the split is rebuilt from "
            + os.path.join(HARNESS_DIR, "cases", "cases_own_repos.jsonl") + " with seed 42 and saved there")
        cases = rebuild_eval_split()
        write_jsonl(cases, os.path.join(DRIVE_DIR, EVAL_NAME))
    say("eval cases: " + str(len(cases)))
    if len(cases) != EXPECTED_CASES:
        raise SystemExit("expected " + str(EXPECTED_CASES) + " eval cases, found " + str(len(cases))
                         + " in " + (path if path else os.path.join(DRIVE_DIR, EVAL_NAME)))
    return cases


def case_name(case: Dict[str, Any]) -> str:
    """One case as module::function, the name the answer files and the scorer both use."""
    return case["module"] + "::" + case["function"]


def select_scored_cases(cases: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """The fixed subset both arms are scored on: a seeded shuffle, the first count of it, back in file order."""
    if count >= len(cases):
        say("scoring all " + str(len(cases)) + " eval cases")
        return list(cases)
    order = list(range(len(cases)))
    random.Random(SUBSET_SEED).shuffle(order)
    subset = []
    for index in sorted(order[:count]):
        subset.append(cases[index])
    say("scoring " + str(len(subset)) + " of " + str(len(cases)) + " eval cases: the same subset for both arms, "
        "drawn once by a seeded shuffle, seed " + str(SUBSET_SEED))
    return subset


def subset_kind_counts(cases: List[Dict[str, Any]]) -> Dict[str, int]:
    """How many cases of each bug kind the subset carries, so a skewed draw is visible rather than implied."""
    from blamebench.cases import kind_counts
    return kind_counts(cases)


def load_pairs() -> List[Dict[str, Any]]:
    """The 614 training pairs from the Drive folder; when the file is not there, the copy in the repo is used."""
    path = drive_file(PAIRS_NAME)
    if path:
        say("training pairs from the drive folder: " + path)
        pairs = read_jsonl(path)
    else:
        repo_path = os.path.join(HARNESS_DIR, PAIRS_NAME)
        say(PAIRS_NAME + " is not in " + DRIVE_DIR + ", so the copy in the repo is used: " + repo_path)
        if not os.path.isfile(repo_path):
            raise SystemExit(PAIRS_NAME + " is in neither " + DRIVE_DIR + " nor " + repo_path
                             + ", so there are no training pairs to train on")
        pairs = read_jsonl(repo_path)
        copy_to_drive(repo_path, PAIRS_NAME)
    say("training pairs: " + str(len(pairs)))
    if len(pairs) != EXPECTED_PAIRS:
        raise SystemExit("expected " + str(EXPECTED_PAIRS) + " pairs, found " + str(len(pairs)))
    return pairs


def split_pairs(pairs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The training pairs and the held-out pairs, split once with a fixed seed so every run matches."""
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    held_out = set(order[:VALIDATION_PAIRS])
    training = []
    validation = []
    for index, pair in enumerate(pairs):
        if index in held_out:
            validation.append(pair)
        else:
            training.append(pair)
    say("training pairs: " + str(len(training)) + " | validation pairs: " + str(len(validation)) + " | seed "
        + str(SEED))
    return training, validation


def build_case_prompt(case: Dict[str, Any]) -> str:
    """The benchmark's own prompt text for one case, built by her prompt module rather than copied here."""
    from blamebench.prompt import build_prompt
    return build_prompt(case["failing_test"], case["short_summary"], case["traceback"], case["candidates"])


def check_prompt_hash(cases: List[Dict[str, Any]]) -> None:
    """Stop when the prompt has drifted, because a different question is not comparable."""
    digest = hashlib.sha256(build_case_prompt(cases[0]).encode("utf-8")).hexdigest()
    say("prompt hash of case 1: " + digest)
    if digest != PROMPT_SHA256:
        raise SystemExit("the prompt no longer matches the benchmark's prompt, so this run would not be comparable")


def check_hub_access() -> None:
    """Runs only when PUSH_TO_HUB is True: checks the token and its account before any GPU time is spent."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("PUSH_TO_HUB is True but HF_TOKEN is not set in this session. In Colab click the key "
                         "icon in the left sidebar, add a secret named HF_TOKEN, switch notebook access on, "
                         "then run this cell again; or set PUSH_TO_HUB back to False.")
    from huggingface_hub import whoami
    try:
        account = whoami(token=token)["name"]
    except Exception as error:
        raise SystemExit("the HF_TOKEN was rejected: " + type(error).__name__ + " " + str(error)[:200])
    owner = ADAPTER_REPO_ID.split("/")[0]
    say("hugging face account: " + account + " | adapter repo: " + ADAPTER_REPO_ID)
    if account.lower() != owner.lower():
        raise SystemExit("the token belongs to " + account + " but this cell would push to " + ADAPTER_REPO_ID
                         + ", which it does not own. Set ADAPTER_REPO_ID to " + account + "/"
                         + ADAPTER_REPO_ID.split("/")[1] + " and run the cell again.")

# --- step 4: the tokenizer and the model's own chat template ---

def load_tokenizer() -> Any:
    """The model's own tokenizer, with a pad token and a left cut, because the candidates sit at the end."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # If a prompt ever runs past the limit, keep the end: the candidate functions matter more than the rules block.
    tokenizer.truncation_side = "left"
    return tokenizer


def ensure_chat_template(tokenizer: Any) -> None:
    """LFM2.5 keeps its template in chat_template.jinja, so load that file when the tokenizer did not."""
    if tokenizer.chat_template:
        say("chat template: from the model repo, as the tokenizer loaded it")
        return
    from huggingface_hub import hf_hub_download
    template_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
    with open(template_path, encoding="utf-8") as handle:
        tokenizer.chat_template = handle.read()
    say("chat template: read from " + template_path)


def chat_prompt(tokenizer: Any, prompt: str) -> str:
    """The benchmark prompt inside the model's own chat template, with the answer turn opened."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_tokens(tokenizer: Any, text: str) -> int:
    """How many tokens one already-templated prompt costs this tokenizer."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def resolve_sequence_cap(tokenizer: Any, cases: List[Dict[str, Any]], pairs: List[Dict[str, Any]]) -> int:
    """The 2048 token cap unless this tokenizer needs more, and the longest prompt is always printed."""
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
    say("longest eval prompt: " + str(longest_eval) + " tokens | longest training prompt: " + str(longest_pair)
        + " tokens")
    if longest_eval <= MAX_SEQ_TOKENS and longest_pair <= MAX_SEQ_TOKENS:
        say("sequence cap: " + str(MAX_SEQ_TOKENS) + " tokens")
        return MAX_SEQ_TOKENS
    say("this tokenizer needs more room than the " + str(MAX_SEQ_TOKENS) + " token cap, so the cap is raised to "
        + str(RAISED_SEQ_TOKENS) + " and the report says so")
    return RAISED_SEQ_TOKENS


def quant_config() -> BitsAndBytesConfig:
    """4-bit weights in nf4 with a second round of quantisation, computed in fp16 because a T4 has no bf16."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model() -> Any:
    """A fresh 4-bit copy of the base model, about 1.5 GiB of weights instead of about 5 GiB in fp16."""
    # 0 is cuda:0, and resolve_device has already stopped the run if there is no GPU to put it on.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config(),
        torch_dtype=torch.float16,
        device_map={"": 0},
        attn_implementation=ATTN_IMPLEMENTATION,
    )
    say("attention implementation in use: " + str(getattr(model.config, "_attn_implementation", None)
                                                 or getattr(model.config, "attn_implementation", "unknown")))
    say("conv blocks in use: " + conv_kernel_state())
    model.eval()
    return model


# --- the reply parser and the scorer, the same ones the Qwen rows used ---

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


def dicts_in(text: str) -> List[Dict[str, Any]]:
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


def parse_answer(text: str) -> Dict[str, Any]:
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


def parse_status(answer: Dict[str, Any]) -> str:
    """answered, missing_keys or no_json, so an object without the five keys is never counted as answered."""
    if not answer:
        return "no_json"
    for key in REQUIRED_KEYS:
        if key not in answer:
            return "missing_keys"
    return "answered"


def score_reply(reply: str, case: Dict[str, Any]) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """The parsed answer, its parse state and its score, from her scorer and the parser above."""
    from blamebench.score import score_answer
    answer = parse_answer(reply)
    status = parse_status(answer)
    score = score_answer(answer, case)
    # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
    score["valid_json"] = status == "answered"
    return answer, status, score

# --- step 5 and step 8: one scoring pass, used before and after training ---

def generate(model: Any, tokenizer: Any, prompt: str, device: str, seq_cap: int) -> Dict[str, Any]:
    """One greedy reply, one case at a time, plus whether the reply ran into the token cap."""
    # The cache is off while the weights are being trained, and generation needs it on, so it is set here and put back.
    previous_cache_setting = model.config.use_cache
    model.config.use_cache = True
    try:
        # add_special_tokens is off because the chat template already opens with this model's BOS token.
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=seq_cap,
                           add_special_tokens=False).to(device)
        started = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
        seconds = time.time() - started
    finally:
        model.config.use_cache = previous_cache_setting
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    count = int(new_tokens.shape[0])
    hit_cap = count >= MAX_NEW_TOKENS
    del inputs, out
    return {"text": text, "hit_token_cap": hit_cap, "tokens": count, "seconds": round(seconds, 2),
            "tokens_per_second": round(count / seconds, 2) if seconds > 0 else 0.0}


def score_model(model: Any, tokenizer: Any, cases: List[Dict[str, Any]], answer_path: str, device: str,
                seq_cap: int, label: str) -> List[Dict[str, Any]]:
    """Asks the model every case once, in order, and writes one record per case as it goes."""
    prompts = []
    for case in cases:
        prompts.append(chat_prompt(tokenizer, build_case_prompt(case)))
    rows = []
    reset_peak_memory()
    started = time.time()
    # Line buffered, because this file lives on Drive and a session can die between two cases.
    with open(answer_path, "w", encoding="utf-8", buffering=1) as handle:
        for index, case in enumerate(cases):
            reply = generate(model, tokenizer, prompts[index], device, seq_cap)
            answer, status, score = score_reply(reply["text"], case)
            row = {"i": index, "case": case_name(case), "answer": answer,
                   "parse": status, "score": score, "hit_token_cap": reply["hit_token_cap"],
                   "tokens": reply["tokens"], "seconds": reply["seconds"],
                   "tokens_per_second": reply["tokens_per_second"], "reply": reply["text"],
                   "peak_gpu_gib": peak_memory_gib()}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                say("scored " + str(index + 1) + " of " + str(len(cases)) + " in " + label
                    + " | peak GPU " + format(peak_memory_gib(), ".2f") + " GiB")
    say(label + " took " + format((time.time() - started) / 60, ".1f") + " minutes | peak GPU "
        + format(peak_memory_gib(), ".2f") + " GiB")
    print_parse_counts(label, rows)
    return rows


def count_status(rows: List[Dict[str, Any]], status: str) -> int:
    """How many rows ended in one parse state: answered, missing_keys or no_json."""
    total = 0
    for row in rows:
        if row.get("parse") == status:
            total = total + 1
    return total


def count_cap_hits(rows: List[Dict[str, Any]]) -> int:
    """How many replies in this run ran into the answer budget, which is a budget problem and not a wrong answer."""
    hits = 0
    for row in rows:
        if row.get("hit_token_cap"):
            hits = hits + 1
    return hits


def print_parse_counts(label: str, rows: List[Dict[str, Any]]) -> None:
    """The parse numbers of one run on one line, so a template problem cannot be read as a weak model."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = count_cap_hits(rows)
    say(label + ": " + str(answered) + " of " + str(asked) + " | parse rate " + format(parse_rate, ".4f")
        + " | cap hits " + str(cap_hits) + " | no JSON " + str(count_status(rows, "no_json"))
        + " | missing keys " + str(count_status(rows, "missing_keys")))
    if asked and answered < asked // 2:
        say("WARNING: more than half the replies were not a complete five-key answer. Read the replies in the "
            "answers file before trusting anything below.")
    if asked and cap_hits > asked // 2:
        say("WARNING: " + str(cap_hits) + " of " + str(asked) + " replies in " + label + " ran into the "
            + str(MAX_NEW_TOKENS) + " token answer budget, so those replies were cut before their JSON. Raise "
            "MAX_NEW_TOKENS and rerun; nothing else needs to change.")

# --- step 6: the adapter, rank 8 on the attention projections ---

def encode_pair(tokenizer: Any, pair: Dict[str, Any], seq_cap: int) -> Tuple[Dict[str, Any], bool]:
    """One training example as token ids, plus whether its prompt had to be cut to fit the cap."""
    prompt_ids = tokenizer(chat_prompt(tokenizer, pair["prompt"]), add_special_tokens=False)["input_ids"]
    answer_text = json.dumps(pair["answer"], ensure_ascii=False) + tokenizer.eos_token
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    room = max(seq_cap - len(answer_ids), 0)
    cut = len(prompt_ids) > room
    if cut:
        if room > 0:
            prompt_ids = prompt_ids[len(prompt_ids) - room:]
        else:
            prompt_ids = []
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}, cut


def build_dataset(tokenizer: Any, pairs: List[Dict[str, Any]], seq_cap: int) -> Dataset:
    """Every pair encoded, with the count of prompts that had to be cut printed beside it."""
    encoded = []
    cut = 0
    for pair in pairs:
        item, was_cut = encode_pair(tokenizer, pair, seq_cap)
        encoded.append(item)
        if was_cut:
            cut = cut + 1
    say("training prompts cut for length: " + str(cut) + " of " + str(len(pairs)))
    return Dataset.from_list(encoded)


class PadCollator:
    """Pads each batch to its longest sequence, the one piece of shared state being the pad token id."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        width = 0
        for item in batch:
            if len(item["input_ids"]) > width:
                width = len(item["input_ids"])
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


def attention_targets(model: Any) -> List[str]:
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


def lora_config(model: Any) -> LoraConfig:
    """Rank 8 on the attention projections of every attention layer, and nothing on the conv blocks."""
    targets = attention_targets(model)
    say("attention projections found: " + str(len(targets)) + " in " + str(len(targets) // 4) + " attention layers")
    if not targets:
        raise SystemExit("no attention projections were found, so there is nothing to train; "
                         "this model's attention module is not named self_attn")
    return LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                      task_type="CAUSAL_LM", target_modules=targets)


def enable_checkpointing(model: Any) -> None:
    """Gradient checkpointing with the non-reentrant path, which is the one that keeps the warnings away."""
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()


def prepare_tuned_model() -> Any:
    """A fresh 4-bit copy of the base model with the rank 8 LoRA attached and the cache set for training."""
    model = load_model()
    model = prepare_model_for_kbit_training(model)
    tuned_model = get_peft_model(model, lora_config(model))
    # Checkpointing trades a second forward pass for the stored activations, which is the trade this T4 needs.
    enable_checkpointing(tuned_model)
    # Set here rather than left to the trainer, because checkpointing and the key/value cache cannot both be on.
    tuned_model.config.use_cache = False
    tuned_model.print_trainable_parameters()
    return tuned_model


def newest_checkpoint(folder: str) -> str:
    """The highest-numbered checkpoint in this folder, or an empty string when there is none."""
    if not os.path.isdir(folder):
        return ""
    newest = ""
    newest_step = -1
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if not os.path.isdir(path):
            continue
        if not name.startswith("checkpoint-"):
            continue
        tail = name[len("checkpoint-"):]
        if not tail.isdigit():
            continue
        step = int(tail)
        if step > newest_step:
            newest_step = step
            newest = path
    return newest


def training_args(output_dir: str, steps: int) -> TrainingArguments:
    """The Qwen run's optimiser settings, plus a checkpoint on Drive every CHECKPOINT_STEPS steps."""
    if steps > 0:
        return TrainingArguments(output_dir=output_dir, max_steps=steps, per_device_train_batch_size=BATCH_SIZE,
                                 gradient_accumulation_steps=1, learning_rate=LEARNING_RATE, logging_steps=1,
                                 save_strategy="no", fp16=True, report_to="none", seed=SEED)
    return TrainingArguments(output_dir=output_dir, num_train_epochs=EPOCHS,
                             per_device_train_batch_size=BATCH_SIZE,
                             gradient_accumulation_steps=GRAD_ACCUM, learning_rate=LEARNING_RATE,
                             logging_steps=10, save_strategy="steps", save_steps=CHECKPOINT_STEPS,
                             save_total_limit=CHECKPOINTS_KEPT, fp16=True, report_to="none", seed=SEED)


def sequence_loss(logits: Any, labels: Any, chunk: int = 512) -> Tuple[float, int]:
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


def validation_loss(model: Any, tokenizer: Any, pairs: List[Dict[str, Any]], seq_cap: int) -> float:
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


def mean_of(values: List[float]) -> float:
    """The average of these numbers, or nan when the list is empty."""
    if not values:
        return float("nan")
    return sum(values) / len(values)


def percentile_of(values: List[float], share: float) -> float:
    """One percentile of a list, by nearest rank, so p50 and p95 are the same numbers on every run."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = int(round(share * (len(ordered) - 1)))
    return ordered[position]


def logged_epochs(path: str) -> List[int]:
    """The epoch numbers the training log already carries, which a resumed run must not write a second time."""
    epochs = []
    for row in read_csv_rows(path):
        try:
            epochs.append(int(float(row.get("epoch", ""))))
        except (TypeError, ValueError):
            continue
    return epochs


def append_training_row(path: str, epoch: int, train_loss: float, held_out_loss: float, learning_rate: float,
                        seconds: float, peak_gib: float) -> None:
    """Add one epoch to the training log, writing the header when the file does not exist yet."""
    fresh = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as handle:
        if fresh:
            handle.write("epoch,train_loss,validation_loss,learning_rate,elapsed_seconds,peak_gpu_gib\n")
        handle.write(str(epoch) + "," + format(train_loss, ".4f") + "," + format(held_out_loss, ".4f") + ","
                     + format(learning_rate, ".8f") + "," + format(seconds, ".1f") + ","
                     + format(peak_gib, ".3f") + "\n")


class StepLog(TrainerCallback):
    """One flushed line and one CSV row per logging step: step, loss, learning rate, peak GPU memory."""

    def __init__(self, path: str, started: float) -> None:
        self.path = path
        self.started = started
        self.header_written = os.path.exists(path)

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None,
               **kwargs: Any) -> None:
        if not logs:
            return
        if "loss" not in logs:
            return
        loss = float(logs["loss"])
        rate = float(logs.get("learning_rate") or 0.0)
        peak = peak_memory_gib()
        seconds = time.time() - self.started
        self.write_row(int(state.global_step), loss, rate, peak, seconds)
        say("step " + str(int(state.global_step)) + " | loss " + format(loss, ".4f") + " | lr "
            + format(rate, ".3g") + " | peak GPU " + format(peak, ".2f") + " GiB | "
            + format(seconds, ".1f") + " s")

    def write_row(self, step: int, loss: float, rate: float, peak: float, seconds: float) -> None:
        """One row of the step log, which is the file the loss curve is drawn from."""
        with open(self.path, "a", encoding="utf-8") as handle:
            if not self.header_written:
                handle.write("step,loss,learning_rate,peak_gpu_gib,elapsed_seconds\n")
                self.header_written = True
            handle.write(str(step) + "," + format(loss, ".4f") + "," + format(rate, ".8f") + ","
                         + format(peak, ".3f") + "," + format(seconds, ".1f") + "\n")


def free_gpu() -> None:
    """Drop whatever the last step held, so the next model has the card to itself."""
    gc.collect()
    torch.cuda.empty_cache()


class EpochLog(TrainerCallback):
    """One log row per epoch plus a held-out loss and a sample reply, so a run shows whether it is learning."""

    def __init__(self, model: Any, tokenizer: Any, validation: List[Dict[str, Any]], seq_cap: int, log_path: str,
                 started: float) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.validation = validation
        self.seq_cap = seq_cap
        self.log_path = log_path
        self.started = started
        self.seen = 0
        self.logged_epochs = logged_epochs(log_path)

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        rows = state.log_history[self.seen:]
        self.seen = len(state.log_history)
        losses = []
        rates = []
        for row in rows:
            if "loss" in row:
                losses.append(row["loss"])
            if row.get("learning_rate"):
                rates.append(row["learning_rate"])
        epoch = int(round(state.epoch or 0))
        train_loss = mean_of(losses)
        held_out = validation_loss(self.model, self.tokenizer, self.validation, self.seq_cap)
        seconds = time.time() - self.started
        rate = rates[-1] if rates else args.learning_rate
        if epoch in self.logged_epochs:
            say("epoch " + str(epoch) + " already has a row in the training log from the session that was cut "
                "short, so that row is kept and the numbers below are this session's")
        else:
            append_training_row(self.log_path, epoch, train_loss, held_out, rate, seconds, peak_memory_gib())
            self.logged_epochs.append(epoch)
        say("epoch " + str(epoch) + " | train loss " + format(train_loss, ".4f") + " | validation loss "
            + format(held_out, ".4f") + " | lr " + format(rate, ".3g") + " | peak GPU "
            + format(peak_memory_gib(), ".2f") + " GiB | " + format(seconds, ".1f") + " seconds")
        show_sample_outputs(self.model, self.tokenizer, self.validation, self.seq_cap, epoch)


def show_sample_outputs(model: Any, tokenizer: Any, pairs: List[Dict[str, Any]], seq_cap: int,
                        epoch: int) -> None:
    """One held-out pair answered in full at this checkpoint, beside what the right answer was."""
    was_training = model.training
    model.eval()
    for index, pair in enumerate(pairs[:SAMPLE_OUTPUTS]):
        reply = generate(model, tokenizer, chat_prompt(tokenizer, pair["prompt"]), str(model.device), seq_cap)
        say("epoch " + str(epoch) + " | sample reply " + str(index + 1) + " of " + str(SAMPLE_OUTPUTS))
        say("  expected: " + json.dumps(pair["answer"], sort_keys=True)[:400])
        say("  actual:   " + reply["text"].strip()[:400].replace("\n", " "))
    if was_training:
        model.train()
    free_gpu()


def print_training_log(path: str) -> None:
    """The epoch log as it was written, so the notebook shows it without opening the file."""
    if not os.path.exists(path):
        say("no training log at " + path)
        return
    say("training log: " + path)
    with open(path, encoding="utf-8") as handle:
        say(handle.read().strip())


def training_rows(path: str) -> List[Dict[str, str]]:
    """The training log's rows as dicts, one per epoch."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def print_loss_trend(path: str) -> None:
    """The first and the last epoch's losses on one line, so an overfitting trend is obvious."""
    rows = training_rows(path)
    if len(rows) < 2:
        say("the training log has " + str(len(rows)) + " epoch rows, so there is no first-to-last trend to show")
        return
    say("held-out loss: first epoch " + rows[0]["validation_loss"] + " | last epoch "
        + rows[-1]["validation_loss"] + " | train loss: first epoch " + rows[0]["train_loss"] + " | last epoch "
        + rows[-1]["train_loss"])


def train_adapter(tokenizer: Any, pairs: List[Dict[str, Any]], seq_cap: int) -> Any:
    """Trains the rank 8 LoRA on the training split, logging every step and one sample reply per epoch."""
    training_pairs, validation_pairs = split_pairs(pairs)
    tuned_model = prepare_tuned_model()
    dataset = build_dataset(tokenizer, training_pairs, seq_cap)
    adapter_dir = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    log_path = os.path.join(WORK_DIR, TRAINING_LOG_NAME)
    step_path = os.path.join(WORK_DIR, STEP_LOG_NAME)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    planned_steps = (len(training_pairs) // GRAD_ACCUM) * EPOCHS
    resume_from = newest_checkpoint(CHECKPOINT_DIR)
    if resume_from:
        say("resuming from " + resume_from)
        say("resumed: the step count, the optimiser state and the learning rate schedule")
        say("not resumed: the seconds column starts again at zero, so the loss curve is continuous in steps "
            "and not in wall clock, and the epoch rows already in the log are kept as they were")
        say("this run is " + str(planned_steps) + " steps in total: a checkpoint already at that step has "
            "nothing left to train, so the cell only re-scores. Delete " + CHECKPOINT_DIR + " to train again "
            "from scratch.")
    elif os.path.exists(step_path):
        os.remove(step_path)
    args = training_args(CHECKPOINT_DIR, 0)
    started = time.time()
    reset_peak_memory()
    trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset,
                      data_collator=PadCollator(tokenizer.pad_token_id),
                      callbacks=[StepLog(step_path, started),
                                 EpochLog(tuned_model, tokenizer, validation_pairs, seq_cap, log_path, started)])
    say("training started: " + str(len(training_pairs)) + " pairs, rank " + str(LORA_R) + ", " + str(EPOCHS)
        + " epochs, batch " + str(BATCH_SIZE) + " with " + str(GRAD_ACCUM) + " accumulated steps")
    say("a checkpoint goes to " + CHECKPOINT_DIR + " every " + str(CHECKPOINT_STEPS) + " steps, keeping the "
        + "last " + str(CHECKPOINTS_KEPT))
    trainer.train(resume_from_checkpoint=resume_from or None)
    say("training took " + format((time.time() - started) / 60, ".1f") + " minutes | peak GPU "
        + format(peak_memory_gib(), ".2f") + " GiB")
    tuned_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    say("adapter written to " + adapter_dir + " " + str(sorted(os.listdir(adapter_dir))))
    tuned_model.eval()
    return tuned_model


# --- the curves and the measurement files ---

def read_csv_rows(path: str) -> List[Dict[str, str]]:
    """Every row of one CSV file as a dict, or an empty list when the file is not there."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def column_values(rows: List[Dict[str, str]], key: str) -> List[float]:
    """One numeric column of these rows, skipping any row where it is missing or not a number."""
    values = []
    for row in rows:
        text = row.get(key, "")
        try:
            values.append(float(text))
        except (TypeError, ValueError):
            continue
    return values


def save_curves(step_path: str, training_path: str) -> str:
    """The loss curve and the learning rate curve as one PNG in the working folder, or an empty string."""
    step_rows = read_csv_rows(step_path)
    epoch_rows = read_csv_rows(training_path)
    if not step_rows:
        say("no step log, so no curves are drawn")
        return ""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plot
    except Exception as error:
        say("matplotlib is not available, so the curves stay in the CSV files: " + type(error).__name__)
        return ""
    steps = column_values(step_rows, "step")
    losses = column_values(step_rows, "loss")
    rates = column_values(step_rows, "learning_rate")
    figure, (top, bottom) = plot.subplots(2, 1, figsize=(8, 6))
    top.plot(steps, losses, color="tab:blue", label="training loss")
    if epoch_rows:
        epochs = column_values(epoch_rows, "epoch")
        held_out = column_values(epoch_rows, "validation_loss")
        top.plot(epochs, held_out, color="tab:orange", marker="o", label="held-out loss per epoch")
    top.set_xlabel("step")
    top.set_ylabel("loss")
    top.set_title("LFM2.5-2.6B, rank " + str(LORA_R) + " LoRA")
    top.legend()
    top.grid(True, alpha=0.3)
    bottom.plot(steps, rates, color="tab:green")
    bottom.set_xlabel("step")
    bottom.set_ylabel("learning rate")
    bottom.set_title("learning rate schedule")
    bottom.grid(True, alpha=0.3)
    figure.tight_layout()
    path = os.path.join(WORK_DIR, CURVE_PNG_NAME)
    figure.savefig(path, dpi=120)
    plot.close(figure)
    say("curves written to " + path)
    return path


def timing_numbers(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """The median and the tail of one run's reply times, and its median speed in tokens a second."""
    seconds = []
    speeds = []
    for row in rows:
        if row.get("tokens", 0) > 0:
            seconds.append(float(row["seconds"]))
            speeds.append(float(row["tokens_per_second"]))
    return {"p50_seconds": round(percentile_of(seconds, 0.50), 2),
            "p95_seconds": round(percentile_of(seconds, 0.95), 2),
            "median_tokens_per_second": round(percentile_of(speeds, 0.50), 2),
            "cases_timed": len(seconds)}


def highest_peak(rows: List[Dict[str, Any]]) -> float:
    """The highest peak GPU memory any case in this run reached, in GiB."""
    highest = 0.0
    for row in rows:
        value = float(row.get("peak_gpu_gib", 0.0))
        if value > highest:
            highest = value
    return highest


def final_validation_loss(training_path: str) -> float:
    """The last epoch's held-out loss, which is the number the training is judged by."""
    rows = read_csv_rows(training_path)
    if not rows:
        return float("nan")
    try:
        return float(rows[-1]["validation_loss"])
    except (KeyError, ValueError):
        return float("nan")


def format_metric(value: float, digits: int) -> str:
    """One measured number as text, or n/a when it was never measured."""
    if value != value:
        return "n/a"
    return format(value, "." + str(digits) + "f")


def measurement_rows(untuned: List[Dict[str, Any]], tuned: List[Dict[str, Any]], training_path: str,
                     training_peak_gib: float, adapter_uploaded: bool) -> List[Tuple[str, str, str]]:
    """Every Phase 3 measurement as one row: name, the untuned run, the adapter run."""
    untuned_timing = timing_numbers(untuned)
    tuned_timing = timing_numbers(tuned)
    held_out = final_validation_loss(training_path)
    rows = [
        ("cases asked", str(len(untuned)), str(len(tuned))),
        ("cases answered", str(count_status(untuned, "answered")), str(count_status(tuned, "answered"))),
        ("p50 seconds a reply", str(untuned_timing["p50_seconds"]), str(tuned_timing["p50_seconds"])),
        ("p95 seconds a reply", str(untuned_timing["p95_seconds"]), str(tuned_timing["p95_seconds"])),
        ("median tokens a second", str(untuned_timing["median_tokens_per_second"]),
         str(tuned_timing["median_tokens_per_second"])),
        ("cases timed", str(untuned_timing["cases_timed"]), str(tuned_timing["cases_timed"])),
        ("peak GPU during scoring, GiB", format_metric(highest_peak(untuned), 2),
         format_metric(highest_peak(tuned), 2)),
        ("peak GPU during training, GiB", format_metric(training_peak_gib, 2), format_metric(training_peak_gib, 2)),
        ("held-out loss, last epoch", format_metric(held_out, 4), format_metric(held_out, 4)),
        ("adapter uploaded", "no", "yes" if adapter_uploaded else "no"),
    ]
    return rows


def write_measurements(rows: List[Tuple[str, str, str]]) -> Tuple[str, str]:
    """The same numbers as a CSV and as a small markdown table, both in the working folder."""
    csv_path = os.path.join(WORK_DIR, METRICS_CSV_NAME)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", MODEL_LABEL, ADAPTER_LABEL])
        for name, untuned_value, tuned_value in rows:
            writer.writerow([name, untuned_value, tuned_value])
    md_path = os.path.join(WORK_DIR, METRICS_MD_NAME)
    lines = ["| metric | " + MODEL_LABEL + " | " + ADAPTER_LABEL + " |", "| --- | --- | --- |"]
    for name, untuned_value, tuned_value in rows:
        lines.append("| " + name + " | " + untuned_value + " | " + tuned_value + " |")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    say("measurements written to " + csv_path + " and " + md_path)
    return csv_path, md_path


def upload_adapter(tuned_model: Any) -> bool:
    """Uploads the adapter only when PUSH_TO_HUB is True, and says whether it landed."""
    if not PUSH_TO_HUB:
        say("PUSH_TO_HUB is False, so nothing is uploaded: the adapter is in "
            + os.path.join(WORK_DIR, ADAPTER_DIR_NAME) + " in the drive folder")
        return False
    adapter_dir = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        say("ADAPTER NOT UPLOADED: PUSH_TO_HUB is True but HF_TOKEN is not set, so the adapter stays in "
            + adapter_dir)
        return False
    try:
        tuned_model.push_to_hub(ADAPTER_REPO_ID, token=token)
    except Exception as error:
        say("ADAPTER NOT UPLOADED: " + type(error).__name__ + " " + str(error)[:300])
        say("the weights are in " + adapter_dir + " in the drive folder, so they survive the session")
        return False
    say("adapter uploaded to https://huggingface.co/" + ADAPTER_REPO_ID)
    return True


# --- the preflight: one step and one reply before the long run ---

def longest_pairs(pairs: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """The pairs with the most characters in their prompt, which are the worst case for memory."""
    lengths = []
    for index, pair in enumerate(pairs):
        lengths.append((len(pair["prompt"]), index))
    lengths.sort(reverse=True)
    longest = []
    for _length, index in lengths[:count]:
        longest.append(pairs[index])
    return longest


def run_preflight(tokenizer: Any, cases: List[Dict[str, Any]], pairs: List[Dict[str, Any]], device: str,
                  seq_cap: int) -> bool:
    """One training step on the longest pairs and one real reply, so a broken session fails in minutes."""
    say("preflight: one training step and one reply")
    worst_case = longest_pairs(pairs, PREFLIGHT_PAIRS)
    say("preflight: the " + str(len(worst_case)) + " longest training prompts, not the first ones")
    tuned_model = None
    reset_peak_memory()
    try:
        tuned_model = prepare_tuned_model()
        dataset = build_dataset(tokenizer, worst_case, seq_cap)
        args = training_args(PREFLIGHT_DIR, 1)
        trainer = Trainer(model=tuned_model, args=args, train_dataset=dataset,
                          data_collator=PadCollator(tokenizer.pad_token_id))
        trainer.train()
        say("preflight: one training step finished | peak GPU " + format(peak_memory_gib(), ".2f") + " GiB")
        reply = generate(tuned_model, tokenizer, chat_prompt(tokenizer, build_case_prompt(cases[0])),
                         device, seq_cap)
        answer, status, _score = score_reply(reply["text"], cases[0])
        say("preflight: one reply, " + str(reply["tokens"]) + " tokens, parse state " + status + " | "
            + reply["text"].strip()[:160].replace("\n", " "))
        if not answer:
            say("preflight note: the reply carried no answer object, which is expected before training")
    # A preflight has to catch every failure, because its one job is to name what would break the long run.
    except Exception as error:
        say("PREFLIGHT FAILED: " + type(error).__name__ + " " + str(error)[:600])
        say(traceback.format_exc()[:1200])
        print_gpu_memory("at the failure")
        return False
    finally:
        del tuned_model
        free_gpu()
    say("PREFLIGHT PASSED: training and generation both work in this session")
    return True


# --- step 9: the numbers, in the same shapes the Qwen rows use ---

def answered_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Only the rows whose reply was a complete five-key answer, which are the only ones scored."""
    answered = []
    for row in rows:
        if row.get("parse") == "answered":
            answered.append(row)
    return answered


def rate(rows: List[Dict[str, Any]], key: str) -> float:
    """How many rows in this set carry one score flag, or zero when the set is empty."""
    if not rows:
        return 0.0
    hits = 0
    for row in rows:
        if row["score"].get(key):
            hits = hits + 1
    return round(hits / len(rows), 4)


def interval(rows: List[Dict[str, Any]], key: str) -> str:
    """The 95 percent Wilson interval for one score flag over this set."""
    total = len(rows)
    if not total:
        return "n/a"
    hits = 0
    for row in rows:
        if row["score"].get(key):
            hits = hits + 1
    z = 1.96
    p = hits / total
    spread = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / spread
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / spread
    # A bound is never below 0 or above 1, and a small negative here would print as -0.0000.
    lower = max(0.0, centre - half)
    upper = min(1.0, centre + half)
    return "[" + format(lower, ".4f") + ", " + format(upper, ".4f") + "]"


def metric_cells(rows: List[Dict[str, Any]], with_valid_json: bool = True) -> str:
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


def row_line(label: str, rows: List[Dict[str, Any]]) -> str:
    """One table row: the parse numbers first, then every accuracy column with its interval."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = count_cap_hits(rows)
    return ("| " + label + " | " + str(asked) + " | " + str(answered) + " | " + format(parse_rate, ".4f")
            + " | " + str(cap_hits) + " | " + str(count_status(rows, "no_json"))
            + " | " + str(count_status(rows, "missing_keys")) + " | " + metric_cells(rows) + " |")


def copied_qwen_line(copied: Dict[str, Any]) -> str:
    """One Qwen row exactly as comparison.md carries it, so the table is not a re-measurement of it."""
    return ("| " + copied["label"] + " | " + str(copied["asked"]) + " | " + str(copied["answered"]) + " | "
            + format(copied["answered"] / copied["asked"], ".4f") + " | " + str(copied["cap_hits"]) + " | "
            + str(copied["no_json"]) + " | " + str(copied["missing_keys"]) + " | "
            + " | ".join([copied["function"], copied["line"], copied["quote"], copied["category"],
                          copied["valid_json"]]) + " |")


def paired_rows(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]],
                                                                                     List[Dict[str, Any]]]:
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


# --- the report, saved and printed ---

def write_report(untuned: List[Dict[str, Any]], tuned: List[Dict[str, Any]], pair_count: int, seq_cap: int,
                 adapter_uploaded: bool, measurements: List[Tuple[str, str, str]],
                 scored_cases: List[Dict[str, Any]], eval_count: int) -> str:
    """Writes the four-row table, the paired tables, the cases scored, the measurements and the caveats."""
    untuned_paired, tuned_paired = paired_rows(untuned, tuned)
    lines = []
    lines.append("# Phase 5: LFM2.5-2.6B before and after a rank " + str(LORA_R) + " LoRA adapter")
    lines.append("")
    lines.append("Model " + MODEL_ID + ", scored on " + date.today().isoformat() + ". LoRA r=" + str(LORA_R)
                 + ", alpha=" + str(LORA_ALPHA) + ", " + str(EPOCHS) + " epochs over " + str(pair_count)
                 + " training pairs with " + str(VALIDATION_PAIRS) + " held out for the validation loss, on the "
                 "attention projections only. Greedy decoding, " + str(MAX_NEW_TOKENS) + " new tokens, "
                 + str(seq_cap) + " token sequences, the model's own chat template on both passes, the "
                 "benchmark's own prompt and scorer for both.")
    lines.append("")
    lines.append("Scored on the same fixed " + str(len(scored_cases)) + " of the " + str(eval_count)
                 + " eval cases for both arms, drawn once by a seeded shuffle (seed " + str(SUBSET_SEED)
                 + ") so every run asks the same questions. The full " + str(eval_count) + " stays one constant "
                 "away: set SCORED_CASES to " + str(eval_count) + " and nothing else changes.")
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
                 + " cases answered out of " + str(len(untuned)) + ", measured in this session on the same "
                 "fixed subset.")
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
                 + str(MAX_NEW_TOKENS) + " token answer budget: a reply cut there loses its JSON, which shows up "
                 "in the parse numbers rather than in the accuracy columns. This run: "
                 + str(count_cap_hits(untuned)) + " of " + str(len(untuned)) + " cap hits before training, "
                 + str(count_cap_hits(tuned)) + " of " + str(len(tuned)) + " after. The earlier cell allowed "
                 "1024 new tokens, which the untuned pass hit on all 162 cases, 156 of them with no JSON at all.")
    lines.append("")
    lines.append("95% Wilson intervals. A case counts as answered only when its reply was a complete five-key "
                 "object; replies with no JSON, and replies that parsed but were missing one or more of the five "
                 "keys, are counted on their own and left out of the accuracy columns, because a reply that never "
                 "became an answer is not a wrong answer.")
    lines.append("")
    lines.append("quote copied exactly means the model reproduced the pre-fix line's text character for character. "
                 "It is a stricter measure than right line number and always lower.")
    lines.append("")
    lines.append("## The cases scored")
    lines.append("")
    lines.append("The same " + str(len(scored_cases)) + " cases for both arms, drawn from the " + str(eval_count)
                 + " eval cases by a seeded shuffle (seed " + str(SUBSET_SEED) + ") and listed in eval-file order."
                 + " A case is named module::function, the name the scorer compares against.")
    lines.append("")
    kind_totals = subset_kind_counts(scored_cases)
    kind_parts = []
    for kind in sorted(kind_totals):
        kind_parts.append(kind + " " + str(kind_totals[kind]))
    lines.append("By bug kind: " + ", ".join(kind_parts) + ".")
    lines.append("")
    lines.append("| # | case | bug kind |")
    lines.append("| --- | --- | --- |")
    for position, case in enumerate(scored_cases):
        lines.append("| " + str(position + 1) + " | " + case_name(case) + " | " + case["kind"] + " |")
    lines.append("")
    lines.append("## Measurements from this run")
    lines.append("")
    lines.append("| metric | " + MODEL_LABEL + " | " + ADAPTER_LABEL + " |")
    lines.append("| --- | --- | --- |")
    for name, untuned_value, tuned_value in measurements:
        lines.append("| " + name + " | " + untuned_value + " | " + tuned_value + " |")
    lines.append("")
    lines.append("p50 and p95 are the median and the tail of one reply's wall clock time, measured per case on "
                 "this card in this session, greedy decoding, batch of one. Peak GPU memory is what the card "
                 "held at the highest point of that phase. The held-out loss is the last epoch's validation "
                 "loss, the same number the epoch log carries.")
    lines.append("")
    lines.append("## The two pairs, side by side")
    lines.append("")
    lines.append("| pair | cases | top-1 function before | top-1 function after |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| Qwen2.5-1.5B-Instruct, before and after its adapter (from comparison.md) | "
                 + str(QWEN_PAIRED_CASES) + " | " + QWEN_PAIRED_UNTUNED + " | " + QWEN_PAIRED_ADAPTER + " |")
    lines.append("| LFM2.5-2.6B, before and after this adapter (this run) | " + str(len(untuned_paired)) + " | "
                 + format(rate(untuned_paired, "function_correct"), ".4f") + " "
                 + interval(untuned_paired, "function_correct") + " | "
                 + format(rate(tuned_paired, "function_correct"), ".4f") + " "
                 + interval(tuned_paired, "function_correct") + " |")
    lines.append("")
    lines.append("The training effect is the second row of each pair: the adapter row minus the untuned row on the "
                 "same cases. The two pairs are not compared with each other, because they rest on different "
                 "cases: Qwen's per-case answers are not in the repo, only its totals, so there is no shared case "
                 "set to pair across the two models. The reply budgets also differ: the Qwen rows used 320 new "
                 "tokens, the LFM2.5 rows use " + str(MAX_NEW_TOKENS) + ", because LFM2.5 opens every answer with "
                 "a think block.")
    lines.append("")
    lines.append("## Where this ran")
    lines.append("")
    lines.append("Google Colab, one free GPU session, on "
                 + (DEVICE_NAME if DEVICE_NAME else "an unrecorded GPU") + ". The two data files and every "
                 + "output of this run are in the Drive folder " + DRIVE_DIR + ": " + UNTUNED_NAME + ", "
                 + TUNED_NAME + ", " + TRAINING_LOG_NAME + ", " + STEP_LOG_NAME + ", " + CURVE_PNG_NAME + ", "
                 + METRICS_CSV_NAME + ", " + METRICS_MD_NAME + " and " + ADAPTER_DIR_NAME + "/.")
    lines.append("")
    lines.append("A free session can end without warning, so the adapter and the trainer state are written "
                 + "to " + CHECKPOINT_DIR + " every " + str(CHECKPOINT_STEPS) + " steps and the last "
                 + str(CHECKPOINTS_KEPT) + " are kept. A rerun of this cell resumes from the newest one: the "
                 + "step count, the optimiser state and the learning rate schedule continue from there. What "
                 + "does not resume is the wall clock: the seconds column starts again at zero and the epoch "
                 + "rows already written are kept as they were, so the loss curve is continuous in steps and "
                 + "not in time. Deleting " + CHECKPOINT_DIR + " is what makes the next run train from scratch "
                 + "again.")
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
                 "the think tag. The answer budget is " + str(MAX_NEW_TOKENS) + " new tokens, twice the 1024 that "
                 "the untuned pass exhausted on every case; the two cap-hit counts above say whether it was "
                 "enough this time. If an arm still hits the cap often, raise MAX_NEW_TOKENS and rerun, and "
                 "nothing else changes.")
    lines.append("- Attention ran on " + ATTN_IMPLEMENTATION + ", because a T4 cannot run flash attention, and the "
                 "conv blocks ran with " + conv_kernel_state() + ". Both are the model's own layers rather than "
                 "the adapter's: the LoRA touches the attention projections only.")
    lines.append("- The conv kernel changes speed, never accuracy: same maths, fewer seconds. It is not a result "
                 "and does not belong in an accuracy column.")
    lines.append("- The eval cases are injected bugs from four repos, with the module already given. A row here "
                 "does not say the model can search a repository or fix anything.")
    lines.append("- Liquid AI's model card recommends LFM2.5 for agentic workloads, tool use, data extraction and "
                 "RAG, and says it is not recommended for agentic coding or knowledge-heavy tasks. The row "
                 "measures what it measures; read it beside that caveat.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- " + UNTUNED_NAME + ": one record per case before training, with the reply, its timing and "
                 "the peak GPU memory at that case.")
    lines.append("- " + TUNED_NAME + ": one record per case after training, the same shape.")
    lines.append("- " + TRAINING_LOG_NAME + ": one row per epoch, with the train loss, the held-out loss, the "
                 "learning rate, the seconds so far and the peak GPU memory.")
    lines.append("- " + STEP_LOG_NAME + ": one row per logging step, which is what the loss curve is drawn from.")
    lines.append("- " + CURVE_PNG_NAME + ": the loss curve and the learning rate curve.")
    lines.append("- " + METRICS_CSV_NAME + " and " + METRICS_MD_NAME + ": the measurements table above, as data.")
    lines.append("- checkpoints/: the trainer state every " + str(CHECKPOINT_STEPS) + " steps, which is what a "
                 + "rerun resumes from.")
    if adapter_uploaded:
        lines.append("- the adapter is on the Hub at https://huggingface.co/" + ADAPTER_REPO_ID
                     + ", with a copy in " + ADAPTER_DIR_NAME + "/.")
    else:
        lines.append("- the adapter was NOT uploaded, because PUSH_TO_HUB is False. It is in "
                     + ADAPTER_DIR_NAME + "/ in the drive folder, so the session ending cannot lose it.")
    lines.append("")
    path = os.path.join(WORK_DIR, REPORT_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


# --- one entry point ---

def print_header() -> None:
    """What this cell measures and what it does not, before anything loads."""
    say("=" * 78)
    say("Phase 5, cell D v3: LFM2.5-2.6B before and after a rank " + str(LORA_R) + " LoRA adapter")
    say("scored on: the same fixed " + str(min(SCORED_CASES, EXPECTED_CASES)) + " of the " + str(EXPECTED_CASES)
        + " eval cases for both arms, subset seed " + str(SUBSET_SEED))
    say("measures: top-1 function, right line number, quote copied exactly, cause category, valid JSON,")
    say("          with parse rate and cap hits beside them, each accuracy column with a 95% interval")
    say("also measures: loss and learning rate curves, held-out loss per epoch, one sample reply per epoch,")
    say("          p50 and p95 reply time, tokens a second, peak GPU memory")
    say("does not measure: any other model's training effect, tool use, repo-wide search")
    say("runs on: Google Colab, free GPU session | data in and out of " + DRIVE_DIR)
    say("upload to Hugging Face: " + ("on" if PUSH_TO_HUB else "off, the adapter stays in the drive folder"))
    say("=" * 78)
    say("model: " + MODEL_ID + " | LoRA rank " + str(LORA_R))


def main() -> None:
    """The whole cell, one step at a time, in the order the log prints."""
    print_header()
    say("step 0: the drive folder")
    mount_drive()
    say("step 1: the environment")
    check_environment()
    install_causal_conv1d()
    say("step 2: the device")
    device = resolve_device()
    set_seeds()
    say("step 3: the harness, the cases and the pairs")
    clone_harness()
    cases = load_eval_cases()
    check_prompt_hash(cases)
    scored_cases = select_scored_cases(cases, SCORED_CASES)
    pairs = load_pairs()
    say("step 4: the tokenizer and the chat template")
    tokenizer = load_tokenizer()
    ensure_chat_template(tokenizer)
    seq_cap = resolve_sequence_cap(tokenizer, scored_cases, pairs)
    if PUSH_TO_HUB:
        check_hub_access()
    say("step 5: the preflight")
    passed = run_preflight(tokenizer, scored_cases, pairs, device, seq_cap)
    if not passed:
        raise SystemExit("the preflight failed, so the full run was not started: read the failure above")
    if PREFLIGHT_ONLY:
        say("PREFLIGHT_ONLY is True, so the cell stops here")
        return
    say("step 6: scoring the untuned model on " + str(len(scored_cases)) + " cases")
    model = load_model()
    print_gpu_memory("after loading")
    untuned = score_model(model, tokenizer, scored_cases, os.path.join(WORK_DIR, UNTUNED_NAME), device, seq_cap,
                          "untuned")
    # The untuned model is finished with, and the adapter needs the memory it was holding.
    del model
    free_gpu()
    print_gpu_memory("after the untuned pass")
    say("step 7: splitting " + str(len(pairs)) + " pairs and training the rank " + str(LORA_R) + " LoRA")
    set_seeds()
    tuned_model = train_adapter(tokenizer, pairs, seq_cap)
    training_peak = peak_memory_gib()
    training_path = os.path.join(WORK_DIR, TRAINING_LOG_NAME)
    step_path = os.path.join(WORK_DIR, STEP_LOG_NAME)
    print_training_log(training_path)
    print_loss_trend(training_path)
    save_curves(step_path, training_path)
    adapter_uploaded = upload_adapter(tuned_model)
    print_gpu_memory("after training")
    say("step 8: scoring the adapter on the same " + str(len(scored_cases)) + " cases")
    tuned = score_model(tuned_model, tokenizer, scored_cases, os.path.join(WORK_DIR, TUNED_NAME), device,
                        seq_cap, "adapter")
    say("step 9: the measurements and the report")
    measurements = measurement_rows(untuned, tuned, training_path, training_peak, adapter_uploaded)
    write_measurements(measurements)
    path = write_report(untuned, tuned, len(pairs) - VALIDATION_PAIRS, seq_cap, adapter_uploaded, measurements,
                        scored_cases, len(cases))
    say("")
    with open(path, encoding="utf-8") as handle:
        say(handle.read())
    say("wrote " + path + ", the two answer files, the curves and the measurement table")
    say("the newest checkpoint in " + CHECKPOINT_DIR + " is what a rerun of this cell resumes from")
    if not adapter_uploaded:
        say("READ THIS: nothing was uploaded to Hugging Face. The adapter is in "
            + os.path.join(WORK_DIR, ADAPTER_DIR_NAME) + " in the drive folder, so the session ending cannot "
            + "lose it.")
    say("step 10: freeing the GPU")
    del tuned_model
    free_gpu()
    print_gpu_memory("after the run")


def run_cell() -> None:
    """Runs main and leaves a readable failure in the log, which is what a killed run otherwise never shows."""
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        say("THE RUN STOPPED WITH AN ERROR")
        say(traceback.format_exc())
        try:
            say("peak GPU when it stopped: " + format(peak_memory_gib(), ".2f") + " GiB")
            print_gpu_memory("when it stopped")
        except Exception:
            say("the GPU state could not be read after the failure")
        raise


if __name__ == "__main__":
    run_cell()

