# Blame-bench Phase 5, cell E: latency and memory of one scoring pass.


import gc
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import date
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any

# --- what is timed, on which model -------------------------------------------------------------

MODEL_ID = "LiquidAI/LFM2.5-2.6B"
MODEL_LABEL = "LFM2.5-2.6B (untuned, 4-bit)"
ADAPTER_LABEL = "LFM2.5-2.6B + LoRA adapter"
# For the Qwen row set MODEL_ID to "Qwen/Qwen2.5-1.5B-Instruct", both labels to the Qwen ones and
# MAX_NEW_TOKENS to 320, so the timings describe the same work as that accuracy row.
WORK_DIR = "/kaggle/working"
TIMINGS_NAME = "timings.jsonl"
REPORT_NAME = "timing.md"
ADAPTER_DIR_NAME = "blamebench-lora-lfm25"
ADAPTER_REPO_ID = "tanyadiwedi78-boop/blamebench-lora-lfm25"
# "working" reads the adapter this session trained, "hub" downloads it, "none" times one row only.
ADAPTER_SOURCE = "working"
# LFM2.5 needs transformers 5 or newer, the same floor the accuracy cell uses.
MIN_TRANSFORMERS_MAJOR = 5
MIN_TRANSFORMERS_MINOR = 0
# The accuracy run's caps, so a latency number describes the same work as the accuracy row.
MAX_SEQ_TOKENS = 3072
RAISED_SEQ_TOKENS = 4096
MAX_NEW_TOKENS = 1024
EXPECTED_CASES = 162
# The first calls on a fresh card are slower, so they are timed and then left out of the percentiles.
WARMUP_CASES = 5
# How often the RAM sampler reads this process's memory while one case runs.
RAM_SAMPLE_SECONDS = 0.05
QUANT_LABEL = "4-bit nf4, double quant, fp16 compute"
# The prompt the benchmark itself sends. If this hash moves, the cell is asking a different question.
PROMPT_SHA256 = "f86082d55084f98f416312f8c38bc1b2b48969d097e247b092a5b347fb3cafb0"
# The harness this cell reuses, cloned from the branch the cell itself lives on.
REPO_URL = "https://github.com/tanyadiwedi78-boop/Blame-bench.git"
REPO_BRANCH = "fix/phase5-cells"
HARNESS_DIR = "/kaggle/working/blame-bench"
PACKAGES_TO_CHECK = ["bitsandbytes", "peft", "datasets", "accelerate", "huggingface_hub"]

# The five keys the answer contract requires, used only to score the replies this pass produces.
REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")

# --- step 1: the environment, before the libraries that depend on it ----------------------------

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
    """Whether the installed transformers knows the lfm2 architecture, which is this run's floor."""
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def check_environment() -> None:
    """What this run will actually use, printed before anything loads."""
    print("torch", torch.__version__, "| built for cuda", torch.version.cuda)
    print("transformers", transformers.__version__)
    print("bitsandbytes", package_version("bitsandbytes"))
    print("peft", package_version("peft"))

# --- step 2: the device, decided once -----------------------------------------------------------

def print_gpu_memory(label: str) -> None:
    """Free and total GPU memory in GiB, so the run says how close it came to the card's limit."""
    free, total = torch.cuda.mem_get_info()
    print(label, "free", format(free / 1024 ** 3, ".2f"), "GiB of", format(total / 1024 ** 3, ".2f"), "GiB")


def resolve_device() -> str:
    """The one device this cell runs on, or a stop: on CPU these numbers would describe the wrong machine."""
    if not torch.cuda.is_available():
        raise SystemExit("no GPU in this session: set Accelerator to GPU T4 x1 in the notebook settings, "
                         "then run this cell again")
    print("device: cuda,", torch.cuda.get_device_name(0))
    print_gpu_memory("before loading")
    return "cuda"


def free_gpu() -> None:
    """Drop whatever the last step held, so the next model has the card to itself."""
    gc.collect()
    torch.cuda.empty_cache()

# --- step 3: the harness and the 162 eval cases --------------------------------------------------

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
    """The eval half of the same split the accuracy runs used: seed 42, split by function, 20 percent held out."""
    from pathlib import Path
    from blamebench.cases import read_cases, split_cases
    cases_path = Path(HARNESS_DIR) / "cases" / "cases_own_repos.jsonl"
    all_cases = read_cases(cases_path)
    print("cases in the repo:", len(all_cases))
    _train, held_out = split_cases(all_cases, 42, 0.8)
    return held_out

# --- step 4: the tokenizer, the chat template and the cap ---------------------------------------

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


def load_tokenizer() -> Any:
    """The model's own tokenizer, with a pad token and a left cut, because the candidates sit at the end."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    return tokenizer


def ensure_chat_template(tokenizer: Any) -> None:
    """LFM2.5 keeps its template in chat_template.jinja, so load that file when the tokenizer did not."""
    if tokenizer.chat_template:
        print("chat template: from the model repo, as the tokenizer loaded it")
        return
    from huggingface_hub import hf_hub_download
    template_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
    with open(template_path, encoding="utf-8") as handle:
        tokenizer.chat_template = handle.read()
    print("chat template: read from", template_path)


def chat_prompt(tokenizer: Any, prompt: str) -> str:
    """The benchmark prompt inside the model's own chat template, with the answer turn opened."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_tokens(tokenizer: Any, text: str) -> int:
    """How many tokens one already-templated prompt costs this tokenizer."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def resolve_sequence_cap(tokenizer: Any, cases: list) -> int:
    """The accuracy run's 3072 unless this tokenizer needs more, and the longest prompt is always printed."""
    longest = 0
    for case in cases:
        length = prompt_tokens(tokenizer, chat_prompt(tokenizer, build_case_prompt(case)))
        if length > longest:
            longest = length
    print("longest eval prompt:", longest, "tokens")
    if longest <= MAX_SEQ_TOKENS:
        print("sequence cap:", MAX_SEQ_TOKENS, "tokens, the same as the accuracy run")
        return MAX_SEQ_TOKENS
    print("this tokenizer needs more room than", MAX_SEQ_TOKENS, "tokens, so the cap is raised to",
          RAISED_SEQ_TOKENS, "and the report says so")
    return RAISED_SEQ_TOKENS

# --- step 5: the model, and the two rows it is timed as ------------------------------------------

def quant_config() -> BitsAndBytesConfig:
    """4-bit weights in nf4 with a second round of quantisation, computed in fp16 because a T4 has no bf16."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model() -> Any:
    """A fresh 4-bit copy of the base model, the same weights the accuracy row was scored with."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config(),
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    model.eval()
    return model


def adapter_path() -> tuple:
    """Where the trained adapter sits, or an empty path and the reason this session has none."""
    if ADAPTER_SOURCE == "none":
        print("ADAPTER_SOURCE is none, so only the untuned row is timed")
        return "", "ADAPTER_SOURCE is set to none in this cell"
    local = os.path.join(WORK_DIR, ADAPTER_DIR_NAME)
    if os.path.isfile(os.path.join(local, "adapter_config.json")):
        print("adapter weights from", local)
        return local, ""
    print("no adapter_config.json in", local)
    if ADAPTER_SOURCE != "hub":
        return "", ("no adapter weights in " + local + ", because the training cell did not run in this "
                    "session; run the training cell first, or set ADAPTER_SOURCE to hub and set HF_TOKEN")
    from huggingface_hub import snapshot_download
    try:
        downloaded = snapshot_download(ADAPTER_REPO_ID)
    except Exception as error:
        print("the adapter download failed:", type(error).__name__, str(error)[:300])
        return "", ("the adapter download from " + ADAPTER_REPO_ID + " failed with " + type(error).__name__
                    + "; set HF_TOKEN in the Kaggle secrets and rerun, or leave this row unmeasured")
    print("adapter weights from", downloaded)
    return downloaded, ""


def load_adapter_model(path: str) -> Any:
    """The base model with the trained adapter on top, which is the row the training effect rests on."""
    from peft import PeftModel
    base = load_model()
    model = PeftModel.from_pretrained(base, path)
    model.eval()
    return model

# --- step 6: one case, one token at a time -------------------------------------------------------

def prefill(model: Any, tokenizer: Any, prompt: str, device: str, seq_cap: int) -> dict:
    """The prompt's forward pass and its first token, timed together as the time to first token."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=seq_cap,
                       add_special_tokens=False).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {"past": out.past_key_values, "next_token": next_token, "attention_mask": attention_mask,
            "prompt_tokens": int(input_ids.shape[1]), "ttft_ms": round(elapsed_ms, 1)}


def decode(model: Any, first: dict, eos_token_id: int, max_new_tokens: int) -> dict:
    """One token at a time from the prefill's cache, timing every step, until EOS or the cap."""
    past = first["past"]
    token = first["next_token"]
    mask = first["attention_mask"]
    generated = [int(token.item())]
    step_ms = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        # Every measured step produces exactly one more token, so steps and tokens never drift apart.
        while len(generated) < max_new_tokens and generated[-1] != eos_token_id:
            mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            torch.cuda.synchronize()
            step_started = time.perf_counter()
            out = model(input_ids=token, attention_mask=mask, past_key_values=past, use_cache=True)
            token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past = out.past_key_values
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - step_started) * 1000.0)
            generated.append(int(token.item()))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if generated[-1] == eos_token_id:
        stop_reason = "eos"
    else:
        stop_reason = "max_new_tokens"
    return {"tokens": generated, "step_ms": step_ms, "decode_ms": round(elapsed_ms, 1),
            "stop_reason": stop_reason}


def tokens_per_second(token_count: int, elapsed_ms: float) -> float:
    """Tokens a second from a count and a duration in milliseconds, or zero when nothing was timed."""
    if token_count <= 0 or elapsed_ms <= 0:
        return 0.0
    return round(token_count / (elapsed_ms / 1000.0), 2)

# --- step 7: the two peaks ----------------------------------------------------------------------

def read_rss_mib() -> float:
    """This process's resident memory in MiB, read from /proc/self/status."""
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    return 0.0


def total_ram_mib() -> float:
    """This machine's physical memory in MiB, read from /proc/meminfo."""
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    return 0.0


class RamSampler:
    """Samples this process's resident memory in the background, so one case has a real peak."""

    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self.peak_mib = 0.0
        self.running = False
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def start(self) -> None:
        """Take the first reading, then keep sampling until stop is called."""
        self.peak_mib = read_rss_mib()
        self.running = True
        self.thread.start()

    def sample(self) -> None:
        """One reading every interval while the case runs."""
        while self.running:
            current = read_rss_mib()
            if current > self.peak_mib:
                self.peak_mib = current
            time.sleep(self.interval_seconds)

    def stop(self) -> float:
        """Stop sampling and return the highest reading, including one last read now."""
        current = read_rss_mib()
        if current > self.peak_mib:
            self.peak_mib = current
        self.running = False
        self.thread.join(timeout=2.0)
        return round(self.peak_mib, 1)

# --- step 8: the reply parser and the scorer, the same ones the accuracy rows used ----------------

def objects_in(text: str) -> list:
    """Every balanced {...} in the text that parses as a JSON dict, in the order they appear."""
    found = []
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index >= 0:
        try:
            parsed, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            parsed = None
            end = 0
        if isinstance(parsed, dict):
            found.append(parsed)
            index = text.find("{", index + end)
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
    found = objects_in(cleaned)
    for candidate in found:
        if all(key in candidate for key in REQUIRED_KEYS):
            return candidate
    if not found:
        return {}
    return found[0]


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
    score["valid_json"] = status == "answered"
    return answer, status, score

# --- step 9: one run of 162 cases ----------------------------------------------------------------

class TimingRun:
    """One model under measurement, holding everything a single case needs to be timed."""

    def __init__(self, model: Any, tokenizer: Any, device: str, seq_cap: int, label: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.seq_cap = seq_cap
        self.label = label

    def measure(self, case: dict, prompt: str, case_index: int, warmup: bool) -> dict:
        """One case end to end: the prompt's forward pass, then one token at a time, with both peaks."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler = RamSampler(RAM_SAMPLE_SECONDS)
        sampler.start()
        started = time.perf_counter()
        first = prefill(self.model, self.tokenizer, prompt, self.device, self.seq_cap)
        decoded = decode(self.model, first, self.tokenizer.eos_token_id, MAX_NEW_TOKENS)
        wall_ms = (time.perf_counter() - started) * 1000.0
        ram_peak_mib = sampler.stop()
        reply = self.tokenizer.decode(decoded["tokens"], skip_special_tokens=True)
        _answer, status, score = score_reply(reply, case)
        gpu_peak_allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
        gpu_peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
        step_ms = decoded["step_ms"]
        row = {
            "run": self.label,
            "case_index": case_index,
            "case": case["module"] + "::" + case["function"],
            "warmup": warmup,
            "prompt_tokens": first["prompt_tokens"],
            "output_tokens": len(decoded["tokens"]),
            "stop_reason": decoded["stop_reason"],
            "ttft_ms": first["ttft_ms"],
            "decode_ms": decoded["decode_ms"],
            "wall_ms": round(wall_ms, 1),
            "step_count": len(step_ms),
            "itl_p50_ms": percentile(step_ms, 0.50),
            "decode_tokens_per_second": tokens_per_second(len(step_ms), decoded["decode_ms"]),
            "end_to_end_tokens_per_second": tokens_per_second(len(decoded["tokens"]), wall_ms),
            "gpu_peak_allocated_mib": round(gpu_peak_allocated, 1),
            "gpu_peak_reserved_mib": round(gpu_peak_reserved, 1),
            "ram_peak_mib": ram_peak_mib,
            "parse": status,
            "score": score,
            "reply": reply,
        }
        del first, decoded
        return row


def time_run(run: TimingRun, cases: list, timings_path: str) -> list:
    """The warmup cases first, then every case once, each row written to the file as it finishes."""
    prompts = []
    for case in cases:
        prompts.append(chat_prompt(run.tokenizer, build_case_prompt(case)))
    rows = []
    warmup_count = min(WARMUP_CASES, len(cases))
    with open(timings_path, "a", encoding="utf-8") as handle:
        for index in range(warmup_count):
            row = run.measure(cases[index], prompts[index], index, True)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            print("warmup", index + 1, "of", warmup_count, "|", format(row["wall_ms"] / 1000.0, ".1f"),
                  "s |", row["output_tokens"], "tokens")
        started = time.time()
        for index, case in enumerate(cases):
            row = run.measure(case, prompts[index], index, False)
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                done = time.time() - started
                left = done / (index + 1) * (len(cases) - index - 1)
                print("timed", index + 1, "of", len(cases), "|", format(done / 60.0, ".1f"),
                      "minutes so far, about", format(left / 60.0, ".1f"), "left")
        print(run.label, "timed in", format((time.time() - started) / 60.0, ".1f"), "minutes")
    return rows


def check_loop_matches_generate(run: TimingRun, case: dict) -> str:
    """Whether the timed loop reproduces generate()'s greedy reply, so the timings describe the same answer."""
    prompt = chat_prompt(run.tokenizer, build_case_prompt(case))
    first = prefill(run.model, run.tokenizer, prompt, run.device, run.seq_cap)
    decoded = decode(run.model, first, run.tokenizer.eos_token_id, MAX_NEW_TOKENS)
    loop_text = run.tokenizer.decode(decoded["tokens"], skip_special_tokens=True).strip()
    inputs = run.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=run.seq_cap,
                           add_special_tokens=False).to(run.device)
    with torch.no_grad():
        out = run.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
    generated = out[0][inputs["input_ids"].shape[1]:]
    generate_text = run.tokenizer.decode(generated, skip_special_tokens=True).strip()
    del first, decoded, inputs, out
    free_gpu()
    if loop_text == generate_text:
        print("loop check: the timed loop and generate() give the same reply for case 1")
        return "the timed loop and generate() produced the same reply for case 1"
    print("loop check: the timed loop and generate() give different replies for case 1")
    print("  loop:    ", loop_text[:200].replace("\n", " "))
    print("  generate:", generate_text[:200].replace("\n", " "))
    return "the timed loop produced a different reply from generate() for case 1, so the method note says why"

# --- step 10: the numbers ------------------------------------------------------------------------

def percentile(values: list, fraction: float) -> float:
    """The nearest-rank percentile of these numbers, so no value is invented between two cases."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(fraction * len(ordered))
    if rank < 1:
        rank = 1
    if rank > len(ordered):
        rank = len(ordered)
    return round(ordered[rank - 1], 2)


def collect(rows: list, key: str) -> list:
    """Every value of one field, in case order, so a percentile can be taken over it."""
    values = []
    for row in rows:
        values.append(row[key])
    return values


def summarise(label: str, rows: list) -> dict:
    """One row of the tables: the percentiles, the totals and the case count they rest on."""
    wall_ms = collect(rows, "wall_ms")
    output_tokens = 0
    wall_seconds = 0.0
    cap_hits = 0
    answered = 0
    correct = 0
    for row in rows:
        output_tokens += row["output_tokens"]
        wall_seconds += row["wall_ms"] / 1000.0
        if row["stop_reason"] == "max_new_tokens":
            cap_hits += 1
        if row["parse"] == "answered":
            answered += 1
        if row["score"]["function_correct"]:
            correct += 1
    summary = {
        "label": label,
        "cases": len(rows),
        "cap_hits": cap_hits,
        "answered": answered,
        "output_tokens": output_tokens,
        "wall_seconds": round(wall_seconds, 1),
        "throughput_tokens_per_second": round(output_tokens / wall_seconds, 2) if wall_seconds > 0 else 0.0,
        "cases_per_minute": round(len(rows) / (wall_seconds / 60.0), 2) if wall_seconds > 0 else 0.0,
        "top1_function": round(correct / len(rows), 4) if rows else 0.0,
        "prompt_tokens_p50": percentile(collect(rows, "prompt_tokens"), 0.50),
        "output_tokens_p50": percentile(collect(rows, "output_tokens"), 0.50),
        "wall_p50_s": round(percentile(wall_ms, 0.50) / 1000.0, 2),
        "wall_p95_s": round(percentile(wall_ms, 0.95) / 1000.0, 2),
        "wall_max_s": round(percentile(wall_ms, 1.00) / 1000.0, 2),
        "ttft_p50_ms": percentile(collect(rows, "ttft_ms"), 0.50),
        "ttft_p95_ms": percentile(collect(rows, "ttft_ms"), 0.95),
        "decode_p50_s": round(percentile(collect(rows, "decode_ms"), 0.50) / 1000.0, 2),
        "decode_p95_s": round(percentile(collect(rows, "decode_ms"), 0.95) / 1000.0, 2),
        "decode_tps_p50": percentile(collect(rows, "decode_tokens_per_second"), 0.50),
        "decode_tps_p95": percentile(collect(rows, "decode_tokens_per_second"), 0.95),
        "itl_p50_ms": percentile(collect(rows, "itl_p50_ms"), 0.50),
        "itl_p95_ms": percentile(collect(rows, "itl_p50_ms"), 0.95),
        "gpu_peak_p50_mib": percentile(collect(rows, "gpu_peak_allocated_mib"), 0.50),
        "gpu_peak_p95_mib": percentile(collect(rows, "gpu_peak_allocated_mib"), 0.95),
        "gpu_peak_max_mib": percentile(collect(rows, "gpu_peak_allocated_mib"), 1.00),
        "gpu_reserved_max_mib": percentile(collect(rows, "gpu_peak_reserved_mib"), 1.00),
        "ram_peak_p50_mib": percentile(collect(rows, "ram_peak_mib"), 0.50),
        "ram_peak_p95_mib": percentile(collect(rows, "ram_peak_mib"), 0.95),
        "ram_peak_max_mib": percentile(collect(rows, "ram_peak_mib"), 1.00),
    }
    return summary


def latency_line(summary: dict) -> str:
    """One markdown row of the latency table."""
    cells = []
    cells.append(summary["label"])
    cells.append(str(summary["cases"]))
    cells.append(format(summary["wall_p50_s"], ".2f"))
    cells.append(format(summary["wall_p95_s"], ".2f"))
    cells.append(format(summary["ttft_p50_ms"], ".0f"))
    cells.append(format(summary["ttft_p95_ms"], ".0f"))
    cells.append(format(summary["decode_p50_s"], ".2f"))
    cells.append(format(summary["decode_p95_s"], ".2f"))
    cells.append(format(summary["decode_tps_p50"], ".1f"))
    cells.append(format(summary["decode_tps_p95"], ".1f"))
    cells.append(format(summary["itl_p50_ms"], ".1f"))
    cells.append(format(summary["itl_p95_ms"], ".1f"))
    return "| " + " | ".join(cells) + " |"


def memory_line(summary: dict) -> str:
    """One markdown row of the memory table."""
    cells = []
    cells.append(summary["label"])
    cells.append(str(summary["cases"]))
    cells.append(format(summary["gpu_peak_p50_mib"], ".0f"))
    cells.append(format(summary["gpu_peak_p95_mib"], ".0f"))
    cells.append(format(summary["gpu_peak_max_mib"], ".0f"))
    cells.append(format(summary["gpu_reserved_max_mib"], ".0f"))
    cells.append(format(summary["ram_peak_p50_mib"], ".0f"))
    cells.append(format(summary["ram_peak_p95_mib"], ".0f"))
    cells.append(format(summary["ram_peak_max_mib"], ".0f"))
    return "| " + " | ".join(cells) + " |"


def throughput_line(summary: dict) -> str:
    """One markdown row of the throughput table, with the accuracy cross-check beside it."""
    cells = []
    cells.append(summary["label"])
    cells.append(str(summary["output_tokens"]))
    cells.append(format(summary["wall_seconds"], ".1f"))
    cells.append(format(summary["throughput_tokens_per_second"], ".2f"))
    cells.append(format(summary["cases_per_minute"], ".2f"))
    cells.append(str(summary["cap_hits"]))
    cells.append(str(summary["answered"]) + " of " + str(summary["cases"]))
    cells.append(format(summary["top1_function"], ".4f"))
    return "| " + " | ".join(cells) + " |"

# --- step 11: the report -------------------------------------------------------------------------

def hardware_lines(seq_cap: int) -> list:
    """The hardware and settings every latency table has to carry beside its numbers."""
    properties = torch.cuda.get_device_properties(0)
    total_gib = properties.total_memory / 1024 ** 3
    lines = []
    lines.append("| item | value |")
    lines.append("| --- | --- |")
    lines.append("| GPU | " + torch.cuda.get_device_name(0) + " |")
    lines.append("| GPU memory total | " + format(total_gib, ".2f") + " GiB |")
    lines.append("| GPU compute capability | " + str(properties.major) + "." + str(properties.minor) + " |")
    lines.append("| torch | " + torch.__version__ + " |")
    lines.append("| CUDA the torch build targets | " + str(torch.version.cuda) + " |")
    lines.append("| transformers | " + transformers.__version__ + " |")
    lines.append("| bitsandbytes | " + package_version("bitsandbytes") + " |")
    lines.append("| peft | " + package_version("peft") + " |")
    lines.append("| CPU cores | " + str(os.cpu_count()) + " |")
    lines.append("| system RAM | " + format(total_ram_mib() / 1024.0, ".1f") + " GiB |")
    lines.append("| batch size | 1 case at a time |")
    lines.append("| sequence cap | " + str(seq_cap) + " tokens |")
    lines.append("| new tokens per reply | " + str(MAX_NEW_TOKENS) + " |")
    lines.append("| quantisation | " + QUANT_LABEL + " |")
    lines.append("| decoding | greedy, one token at a time, the cache kept between tokens |")
    lines.append("| warmup cases | " + str(WARMUP_CASES) + ", timed and left out of every percentile |")
    lines.append("| RAM sampling | this process's resident memory every "
                 + str(int(RAM_SAMPLE_SECONDS * 1000)) + " ms |")
    return lines


def write_report(summaries: list, skipped: list, seq_cap: int, loop_check: str) -> str:
    """Writes the hardware block, the three tables and the method notes, and returns the path."""
    lines = []
    lines.append("# Phase 5: latency and memory of one scoring pass")
    lines.append("")
    lines.append("Model " + MODEL_ID + ", measured on " + date.today().isoformat() + ". Each table below has one "
                 "row per model timed in this session, over the " + str(EXPECTED_CASES) + " eval cases the accuracy "
                 "row uses, one case at a time. Nothing here is copied from another run.")
    lines.append("")
    lines.append("## Hardware and settings")
    lines.append("")
    lines.extend(hardware_lines(seq_cap))
    lines.append("")
    lines.append("## Latency")
    lines.append("")
    lines.append("| run | cases | p50 wall (s) | p95 wall (s) | p50 first token (ms) | p95 first token (ms) "
                 "| p50 decode (s) | p95 decode (s) | p50 decode tokens/s | p95 decode tokens/s "
                 "| p50 gap between tokens (ms) | p95 gap between tokens (ms) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for summary in summaries:
        lines.append(latency_line(summary))
    lines.append("")
    lines.append("## Memory")
    lines.append("")
    lines.append("| run | cases | p50 GPU peak (MiB) | p95 GPU peak (MiB) | max GPU peak (MiB) "
                 "| max GPU reserved (MiB) | p50 RAM peak (MiB) | p95 RAM peak (MiB) | max RAM peak (MiB) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for summary in summaries:
        lines.append(memory_line(summary))
    lines.append("")
    lines.append("## Throughput")
    lines.append("")
    lines.append("| run | output tokens | wall seconds | tokens a second | cases a minute | cap hits "
                 "| answered | top-1 function (cross-check) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for summary in summaries:
        lines.append(throughput_line(summary))
    lines.append("")
    lines.append("The last column is not a new accuracy claim: it is the check that this pass asked the same "
                 "questions as the accuracy row. If it differs from the accuracy table for the same model, the "
                 "two runs did not do the same work and the timings describe a different workload.")
    lines.append("")
    if skipped:
        lines.append("## Not measured")
        lines.append("")
        for line in skipped:
            lines.append("- " + line)
        lines.append("")
    lines.append("## How these numbers were measured")
    lines.append("")
    lines.append("- Wall time runs from the start of the prompt's forward pass to the last token, with the card "
                 "synchronised before the clock starts and after the last step, so no work is counted after the "
                 "fact and none is missed.")
    lines.append("- First token is the prompt's forward pass plus the first token's pick: the prefill half, the "
                 "part that grows with prompt length.")
    lines.append("- Decode is every token after the first, one at a time, with the cache kept: the part that grows "
                 "with reply length.")
    lines.append("- Gap between tokens is the median of the per-step times inside each case, then the p50 and p95 "
                 "across cases. It is the number a user feels while a reply types out.")
    lines.append("- Percentiles use nearest rank over the cases, so a reported value is always a case that "
                 "actually ran, never an invented point between two.")
    lines.append("- GPU peak comes from torch's own peak counters, reset at the start of every case: allocated is "
                 "what the tensors took, reserved is what the allocator held. timings.jsonl carries both.")
    lines.append("- RAM peak is this process's resident memory, sampled every " + str(int(RAM_SAMPLE_SECONDS * 1000))
                 + " ms while the case ran. A spike shorter than the interval can be missed.")
    lines.append("- Warmup: the first " + str(WARMUP_CASES) + " cases were timed and left out of every percentile, "
                 "so the first-call cost does not sit in the numbers. Their rows are in timings.jsonl marked warmup.")
    lines.append("- Loop check: " + loop_check + ".")
    lines.append("- Model load time is printed while the cell runs and is not in the percentiles, because it is a "
                 "one-off cost rather than a per-case one.")
    lines.append("- Not measured here: batching, more than one case in flight, a server or queue, any other "
                 "quantisation, and any other GPU. These are single-stream numbers on this card.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- " + TIMINGS_NAME + ": one row per case per run, with prompt tokens, output tokens, stop reason, "
                 "first token, decode, wall, step count, gap p50, both GPU peaks, the RAM peak and the reply.")
    lines.append("- " + REPORT_NAME + ": this file.")
    lines.append("")
    path = os.path.join(WORK_DIR, REPORT_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def print_summary(summaries: list) -> None:
    """The same three tables, printed so the run shows its numbers without opening a file."""
    print("")
    print("latency, seconds and milliseconds")
    for summary in summaries:
        print(" ", summary["label"], "| p50 wall", format(summary["wall_p50_s"], ".2f"),
              "s | p95 wall", format(summary["wall_p95_s"], ".2f"),
              "s | p50 first token", format(summary["ttft_p50_ms"], ".0f"),
              "ms | p50 decode tokens/s", format(summary["decode_tps_p50"], ".1f"),
              "| p50 gap", format(summary["itl_p50_ms"], ".1f"), "ms")
    print("memory, MiB")
    for summary in summaries:
        print(" ", summary["label"], "| p50 GPU peak", format(summary["gpu_peak_p50_mib"], ".0f"),
              "| p95 GPU peak", format(summary["gpu_peak_p95_mib"], ".0f"),
              "| max GPU peak", format(summary["gpu_peak_max_mib"], ".0f"),
              "| p50 RAM peak", format(summary["ram_peak_p50_mib"], ".0f"),
              "| max RAM peak", format(summary["ram_peak_max_mib"], ".0f"))
    print("throughput")
    for summary in summaries:
        print(" ", summary["label"], "|", summary["output_tokens"], "tokens |",
              format(summary["throughput_tokens_per_second"], ".2f"), "tokens a second |",
              format(summary["cases_per_minute"], ".2f"), "cases a minute |", summary["cap_hits"], "cap hits")
    print("")

# --- one entry point -----------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("Phase 5, cell E: latency and memory of one scoring pass")
    print("measures: wall time, time to first token, decode time, tokens a second, the gap between tokens,")
    print("          peak GPU memory and peak RAM, per case, then p50 and p95 across the cases")
    print("does not measure: accuracy (that is the accuracy cell), batching, any other card")
    print("=" * 78)
    print("model:", MODEL_ID)
    print("step 1: the environment")
    check_environment()
    print("step 2: the device")
    device = resolve_device()
    print("step 3: the harness and the eval cases")
    clone_harness()
    cases = load_eval_cases()
    check_prompt_hash(cases)
    print("step 4: the tokenizer, the chat template and the cap")
    tokenizer = load_tokenizer()
    ensure_chat_template(tokenizer)
    seq_cap = resolve_sequence_cap(tokenizer, cases)
    timings_path = os.path.join(WORK_DIR, TIMINGS_NAME)
    with open(timings_path, "w", encoding="utf-8") as handle:
        handle.write("")
    print("timings will be written to", timings_path)
    print("step 5: the untuned model")
    load_started = time.perf_counter()
    model = load_model()
    print("model loaded in", format(time.perf_counter() - load_started, ".1f"), "seconds")
    print_gpu_memory("after loading")
    run = TimingRun(model, tokenizer, device, seq_cap, MODEL_LABEL)
    loop_check = check_loop_matches_generate(run, cases[0])
    print("step 6: timing the untuned pass on", len(cases), "cases")
    untuned_rows = time_run(run, cases, timings_path)
    del model, run
    free_gpu()
    print_gpu_memory("after the untuned pass")
    summaries = [summarise(MODEL_LABEL, untuned_rows)]
    skipped = []
    print("step 7: the adapter")
    adapter, adapter_reason = adapter_path()
    if not adapter:
        skipped.append(ADAPTER_LABEL + " was not measured: " + adapter_reason + ". This row has no numbers "
                       "rather than invented ones.")
        print("the adapter row is skipped, and the report says why")
    else:
        load_started = time.perf_counter()
        adapter_model = load_adapter_model(adapter)
        print("adapter loaded in", format(time.perf_counter() - load_started, ".1f"), "seconds")
        print_gpu_memory("after loading the adapter")
        adapter_run = TimingRun(adapter_model, tokenizer, device, seq_cap, ADAPTER_LABEL)
        print("step 8: timing the adapter pass on", len(cases), "cases")
        adapter_rows = time_run(adapter_run, cases, timings_path)
        summaries.append(summarise(ADAPTER_LABEL, adapter_rows))
        del adapter_model, adapter_run
        free_gpu()
        print_gpu_memory("after the adapter pass")
    print("step 9: the numbers")
    print_summary(summaries)
    print("step 10: writing", REPORT_NAME)
    report_path = write_report(summaries, skipped, seq_cap, loop_check)
    print("")
    print(open(report_path, encoding="utf-8").read())
    print("wrote", report_path, "and", timings_path)


if __name__ == "__main__":
    main()
