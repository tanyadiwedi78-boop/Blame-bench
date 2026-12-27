# Blame-bench Phase 5, cell C: the two LFM2 models, untrained, on the same 162 eval cases.
#
# WHAT THIS MEASURES
#   LiquidAI/LFM2-1.2B and LiquidAI/LFM2-2.6B, exactly as published, on the 162 eval cases the Qwen rows asked.
#   Both run from the Q4_K_M GGUF build inside llama.cpp's own server, so the chat template stored in the
#   GGUF is applied, and every reply is greedy with the same 320 new-token cap the Qwen rows used.
#   The prompt text, the parser, the scorer and the metric columns are the ones the Qwen rows used.
#
# WHAT THIS DOES NOT MEASURE
#   No training, no adapter, no fine-tuning of any kind: these are zero-shot rows.
#   Nothing is rented or paid for: one free Kaggle T4 and two free models from Hugging Face.
#
# THE FOUR ROWS THIS PRINTS
#   Qwen2.5-1.5B-Instruct, untuned    copied from comparison.md, 26 December 2026
#   Qwen2.5-1.5B-Instruct + LoRA      copied from comparison.md, 26 December 2026
#   LFM2-1.2B                         this run
#   LFM2-2.6B                         this run
#   The two Qwen rows are copied, not recomputed, so the only numbers this cell adds are the two LFM2 rows.
#
# BEFORE YOU RUN
#   Notebook settings: Accelerator GPU T4 x1, Internet on. Nothing to upload: the cell clones the repo and
#   downloads both GGUFs itself. One cell, run it and walk away. About 35 to 55 minutes, most of it the
#   one-time llama.cpp build.
#
# IF SOMETHING FAILS
#   A model that will not download, will not load or will not answer gets a row that says so in words, with
#   the tail of the server log, instead of dropping out of the table.

import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

# --- the two models, and where everything is written -------------------------------------------

WORK_DIR = "/kaggle/working"
MODELS_FOLDER = "/kaggle/working/models"
RESULTS_NAME = "results_lfm2.json"
REPORT_NAME = "results_lfm2.md"

MODELS = [
    {"label": "LFM2-1.2B", "repo": "LiquidAI/LFM2-1.2B-GGUF", "file": "LFM2-1.2B-Q4_K_M.gguf",
     "answers": "answers_lfm2_1.2b.jsonl"},
    {"label": "LFM2-2.6B", "repo": "LiquidAI/LFM2-2.6B-GGUF", "file": "LFM2-2.6B-Q4_K_M.gguf",
     "answers": "answers_lfm2_2.6b.jsonl"},
]

# --- llama.cpp, the server, and the decoding both models share ----------------------------------

LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_DIR = "/kaggle/working/llama.cpp"
LLAMA_BUILD_DIR = "/kaggle/working/llama.cpp/build"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8080
BASE_URL = "http://" + SERVER_HOST + ":" + str(SERVER_PORT) + "/v1"
SERVER_ROOT = "http://" + SERVER_HOST + ":" + str(SERVER_PORT)
# The longest eval prompt is 2,958 tokens, so 8,192 leaves room for the answer and the chat template.
CONTEXT_TOKENS = 8192
GPU_LAYERS = 99
# The same cap the Qwen rows used: a correct answer needs about 62 to 83 tokens.
MAX_NEW_TOKENS = 320
REQUEST_TIMEOUT_S = 300
SERVER_START_TIMEOUT_S = 900
EXPECTED_CASES = 162
# After this many cases fail one after another the server is gone, so the model stops instead of grinding.
MAX_FAILURES_IN_A_ROW = 5
# The prompt the benchmark itself sends. If this hash moves, the cell is asking a different question.
PROMPT_SHA256 = "f86082d55084f98f416312f8c38bc1b2b48969d097e247b092a5b347fb3cafb0"

# --- the harness this cell reuses, cloned at the branch it was written on -----------------------

REPO_URL = "https://github.com/tanyadiwedi78-boop/Blame-bench.git"
REPO_BRANCH = "feature/lfm2-gguf-rows"
HARNESS_DIR = "/kaggle/working/blame-bench"

# --- the answer contract, the same five keys the Qwen rows required ----------------------------

REQUIRED_KEYS = ("cause_category", "suspect_function", "evidence_line", "change_type", "confidence")

# --- the two Qwen rows, copied from comparison.md on 26 December 2026 --------------------------

QWEN_UNTUNED = {
    "label": "Qwen2.5-1.5B-Instruct (untuned)",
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

TABLE_HEADER = ("| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys "
                "| top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
TABLE_RULE = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"

# --- step 1: what this session has -------------------------------------------------------------

def run_command(command: list) -> int:
    """Run one command with its output shown, and return its exit code."""
    print("$", " ".join(command))
    return subprocess.call(command)


def describe_machine() -> str:
    """The GPU this session has, or the plain word cpu when there is none."""
    if shutil.which("nvidia-smi") is None:
        print("no nvidia-smi in this session, so llama.cpp would run on the CPU")
        return "cpu"
    output = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                            capture_output=True, text=True)
    print("gpu:", output.stdout.strip() or "nvidia-smi said nothing")
    if output.returncode != 0:
        print("nvidia-smi failed, so llama.cpp would run on the CPU")
        return "cpu"
    return "cuda"

# --- step 2: llama.cpp, built once for this session --------------------------------------------

def clone_llama_cpp() -> str:
    """llama.cpp at today's master, with its commit printed so this build can be named later."""
    if not os.path.isdir(os.path.join(LLAMA_DIR, ".git")):
        code = run_command(["git", "clone", "--depth", "1", LLAMA_REPO_URL, LLAMA_DIR])
        if code != 0:
            raise SystemExit("git could not clone llama.cpp: turn Internet on in the notebook settings and rerun")
    commit = subprocess.check_output(["git", "-C", LLAMA_DIR, "rev-parse", "HEAD"]).decode("utf-8").strip()
    print("llama.cpp commit:", commit)
    return commit


def build_server(backend: str, build_dir: str) -> str:
    """Build llama-server, with CUDA offload when this session has a GPU, and return the binary path."""
    os.makedirs(build_dir, exist_ok=True)
    configure = ["cmake", "-S", LLAMA_DIR, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
                 "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
    if backend == "cuda":
        configure.append("-DGGML_CUDA=ON")
        # The T4 is compute capability 7.5, and building only for it keeps the build short.
        configure.append("-DCMAKE_CUDA_ARCHITECTURES=75")
    else:
        configure.append("-DGGML_CUDA=OFF")
    if run_command(configure) != 0:
        print("cmake could not configure this build")
        return ""
    build = ["cmake", "--build", build_dir, "--config", "Release",
             "-j", str(os.cpu_count() or 2), "--target", "llama-server"]
    if run_command(build) != 0:
        print("cmake could not build llama-server")
        return ""
    return find_server_binary(build_dir)


def find_server_binary(build_dir: str) -> str:
    """The llama-server cmake just wrote, whichever folder this version of llama.cpp puts it in."""
    for candidate in ["bin/llama-server", "tools/server/llama-server", "llama-server"]:
        path = os.path.join(build_dir, candidate)
        if os.path.isfile(path):
            return path
    for folder, _subfolders, files in os.walk(build_dir):
        if "llama-server" in files:
            return os.path.join(folder, "llama-server")
    return ""

# --- step 3: the model file from Hugging Face --------------------------------------------------

def download_gguf(repo_id: str, filename: str) -> str:
    """One GGUF file from Hugging Face into the models folder, and its size printed."""
    from huggingface_hub import hf_hub_download
    os.makedirs(MODELS_FOLDER, exist_ok=True)
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=MODELS_FOLDER)
    print("model file:", path, format(os.path.getsize(path) / 1024 ** 3, ".2f"), "GiB")
    return path

# --- step 4: the server, up on port 8080 ------------------------------------------------------

def server_log_path(label: str) -> str:
    """Where this model's server log goes, so a failure can be read after the run."""
    safe = label.replace(" ", "_").replace(".", "_")
    return os.path.join(WORK_DIR, "llama-server-" + safe + ".log")

def start_server(binary: str, model_path: str, label: str, use_jinja: bool, backend: str):
    """llama.cpp's server in the background, its output going to its own log file."""
    command = [binary, "-m", model_path, "--host", SERVER_HOST, "--port", str(SERVER_PORT),
               "-c", str(CONTEXT_TOKENS), "--threads", str(os.cpu_count() or 2)]
    if backend == "cuda":
        command = command + ["-ngl", str(GPU_LAYERS)]
    if use_jinja:
        # The chat template in the GGUF is Jinja, so this is the flag that applies it as written.
        command.append("--jinja")
    log_path = server_log_path(label)
    handle = open(log_path, "w", encoding="utf-8")
    print("$", " ".join(command))
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
    return process, handle, log_path


def wait_until_ready(process, log_path: str, timeout_s: int = SERVER_START_TIMEOUT_S) -> bool:
    """Poll the server's health endpoint until it answers, or give up and say so."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process.poll() is not None:
            print("the server exited with code", process.returncode)
            print(tail_of(log_path))
            return False
        try:
            with urllib.request.urlopen(SERVER_ROOT + "/health", timeout=5) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(3)
    print("the server did not answer on", SERVER_ROOT + "/health", "within", timeout_s, "seconds")
    print(tail_of(log_path))
    return False


def stop_server(process, handle) -> None:
    """Stop the server and close its log, so the next model starts with the GPU free."""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)
    if handle is not None:
        handle.close()


def tail_of(path: str, lines: int = 25) -> str:
    """The last few lines of a log file, which is usually where a server says why it stopped."""
    if not os.path.isfile(path):
        return "no log at " + path
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.readlines()
    return "".join(text[-lines:])


def server_props() -> dict:
    """What the server says about the model it loaded, including the chat template it will apply."""
    try:
        with urllib.request.urlopen(SERVER_ROOT + "/props", timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
        print("the server did not describe itself:", error)
        return {}


def open_server(binary: str, model_path: str, label: str, backend: str):
    """A ready server for one model: jinja template first, and the plain template path if that fails."""
    attempts = [True, False]
    for use_jinja in attempts:
        process, handle, log_path = start_server(binary, model_path, label, use_jinja, backend)
        if not wait_until_ready(process, log_path):
            stop_server(process, handle)
            continue
        props = server_props()
        template = str(props.get("chat_template", ""))
        if not template:
            print("the server reports no chat template, so the reply would not be wrapped as the model expects")
        else:
            print("chat template from the GGUF:", template.strip().splitlines()[0][:120])
        if smoke_test():
            print("server ready, jinja template:", use_jinja)
            return process, handle, log_path, use_jinja
        print("the server started but could not answer one short question; trying the other template path")
        stop_server(process, handle)
    raise RuntimeError("llama.cpp's server would not answer on " + SERVER_ROOT)


def smoke_test() -> bool:
    """One tiny request, so a template or memory problem shows up before the 162 real cases start."""
    from blamebench.brain import ask_local_stream
    try:
        reply = ask_local_stream("Reply with the single word ok.", BASE_URL, "local", "not-needed", 120, 16)
    except RuntimeError as error:
        print("the short test request failed:", error)
        return False
    print("short test reply:", reply["text"].strip()[:60])
    return bool(reply["text"].strip())

# --- step 5: the benchmark's own harness, so the prompt, the scorer and the client are hers -----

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
    """The eval half of the same split the Qwen rows used: seed 42, split by function, 20 percent held out."""
    from blamebench.cases import read_cases, split_cases
    from pathlib import Path
    cases_path = Path(HARNESS_DIR) / "cases" / "cases_own_repos.jsonl"
    all_cases = read_cases(cases_path)
    print("cases in the repo:", len(all_cases))
    _train, held_out = split_cases(all_cases, 42, 0.8)
    return held_out


def case_name(case: dict) -> str:
    """How a case is named in every answer file: the module, two colons, then the function."""
    return case["module"] + "::" + case["function"]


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

# --- step 6: the reply parser and the scorer, the same ones the Qwen rows used -----------------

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

# --- step 7: one model, end to end -------------------------------------------------------------

def ask_one(case: dict, model: str) -> dict:
    """One greedy reply to one case from the server on port 8080, timed as it arrives."""
    from blamebench.brain import ask_local_stream
    return ask_local_stream(build_case_prompt(case), BASE_URL, model, "not-needed", REQUEST_TIMEOUT_S,
                            MAX_NEW_TOKENS)


def score_reply(reply: str, case: dict) -> tuple:
    """The parsed answer, its parse state and its score, from her scorer and the parser above."""
    from blamebench.score import score_answer
    answer = parse_answer(reply)
    status = parse_status(answer)
    score = score_answer(answer, case)
    # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
    score["valid_json"] = status == "answered"
    return answer, status, score


def run_model(model: dict, cases: list, binary: str, backend: str) -> dict:
    """Download, serve, ask every case once, score it and write the answer file, or record why not."""
    rows = []
    result = {"label": model["label"], "repo": model["repo"], "file": model["file"],
              "answers": model["answers"], "asked": len(cases), "rows": rows, "error": "",
              "backend": backend, "jinja": None,
              "seconds": 0.0, "tokens_per_second": [], "first_token_ms": []}
    started = time.time()
    process = None
    handle = None
    try:
        model_path = download_gguf(model["repo"], model["file"])
        process, handle, _log, use_jinja = open_server(binary, model_path, model["label"], backend)
        result["jinja"] = use_jinja
        ask_every_case(cases, model, os.path.join(WORK_DIR, model["answers"]), rows)
    except (RuntimeError, OSError, KeyError, ValueError) as error:
        result["error"] = str(error)[:400]
        print("this model did not finish:", result["error"])
    finally:
        stop_server(process, handle)
        result["seconds"] = round(time.time() - started, 1)
        for row in result["rows"]:
            result["tokens_per_second"].append(row["tokens_per_second"])
            result["first_token_ms"].append(row["first_token_ms"])
    print(model["label"], "finished in", result["seconds"], "seconds")
    return result


def ask_every_case(cases: list, model: dict, answer_path: str, rows: list) -> None:
    """Ask the model every case in order, writing one record per case as it goes."""
    failures_in_a_row = 0
    with open(answer_path, "w", encoding="utf-8") as handle:
        for index, case in enumerate(cases):
            try:
                reply = ask_one(case, model["label"])
            except RuntimeError as error:
                failures_in_a_row = failures_in_a_row + 1
                print("case", index + 1, "failed:", error)
                if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                    raise RuntimeError(str(MAX_FAILURES_IN_A_ROW) + " cases in a row failed, the last one: "
                                       + str(error))
                row = broken_row(index, case, str(error))
                rows.append(row)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                continue
            failures_in_a_row = 0
            answer, status, score = score_reply(reply["text"], case)
            row = {"i": index, "case": case_name(case), "answer": answer, "parse": status, "score": score,
                   "hit_token_cap": reply["finish_reason"] == "length" or reply["tokens"] >= MAX_NEW_TOKENS,
                   "tokens": reply["tokens"], "tokens_per_second": reply["tokens_per_second"],
                   "first_token_ms": round(reply["first_token_s"] * 1000, 1),
                   "wall_ms": round(reply["wall_s"] * 1000, 1),
                   "prompt_tokens": reply["prompt_tokens"], "finish_reason": reply["finish_reason"],
                   "reply": reply["text"]}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                print("scored", index + 1, "of", len(cases), "in", model["label"])
    print_parse_counts(model["label"], rows)

# --- step 8: the numbers, in the same shapes the Qwen rows use ---------------------------------

def broken_row(index: int, case: dict, reason: str) -> dict:
    """A record for a case the server never answered, counted as no JSON rather than dropped."""
    return {"i": index, "case": case_name(case), "answer": {}, "parse": "no_json",
            "score": {"valid_json": False, "function_correct": False, "line_number_correct": False,
                      "line_correct": False, "category_correct": False, "change_type_correct": False,
                      "confidence_ok": False},
            "hit_token_cap": False, "tokens": 0, "tokens_per_second": 0.0, "first_token_ms": 0.0,
            "wall_ms": 0.0, "prompt_tokens": 0, "finish_reason": "", "reply": "", "error": reason[:300]}


def print_parse_counts(label: str, rows: list) -> None:
    """One line of parse numbers, so a template problem cannot be misread as a weak model."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    print(label, answered, "of", asked, "| parse rate", format(parse_rate, ".4f"), "| cap hits", cap_hits,
          "| no JSON", count_status(rows, "no_json"), "| missing keys", count_status(rows, "missing_keys"))
    if asked and answered < asked // 2:
        print("WARNING: more than half the replies were not a complete five-key answer. Read the replies in the "
              "answer file before trusting anything below.")


def count_status(rows: list, status: str) -> int:
    """How many rows ended in one parse state: answered, missing_keys or no_json."""
    return sum(1 for row in rows if row.get("parse") == status)


def answered_rows(rows: list) -> list:
    """Only the rows whose reply was a complete five-key answer, which are the only ones scored."""
    return [row for row in rows if row.get("parse") == "answered"]


def rate(rows: list, key: str) -> float:
    """The share of these rows that got one column right, or 0.0 when there are no rows."""
    if not rows:
        return 0.0
    return round(sum(1 for row in rows if row["score"].get(key)) / len(rows), 4)


def interval(rows: list, key: str) -> str:
    """A 95 percent Wilson interval around one column's rate, the same interval the Qwen rows print."""
    total = len(rows)
    if not total:
        return "n/a"
    hits = sum(1 for row in rows if row["score"].get(key))
    z = 1.96
    p = hits / total
    spread = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / spread
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / spread
    low = max(centre - half, 0.0)
    high = min(centre + half, 1.0)
    return "[" + format(low, ".4f") + ", " + format(high, ".4f") + "]"


def metric_cells(rows: list) -> str:
    """The accuracy columns for one run, each with its interval, over the cases it answered."""
    answered = answered_rows(rows)
    cells = []
    for key in ["function_correct", "line_number_correct", "line_correct", "category_correct"]:
        cells.append(format(rate(answered, key), ".4f") + " " + interval(answered, key))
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


def failed_line(result: dict, reason: str) -> str:
    """A row for a model that never got as far as an answer, so it stays visible in the table."""
    return ("| " + result["label"] + " | " + str(result["asked"]) + " | 0 | 0.0000 | n/a | n/a | n/a | "
            + "did not run: " + reason + " | n/a | n/a | n/a | n/a |")


def paired_top1(rows_a: list, rows_b: list) -> tuple:
    """Top-1 function for two runs over only the cases both of them answered."""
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
    hits_a = 0
    hits_b = 0
    for index in common:
        if answered_a[index]["score"].get("function_correct"):
            hits_a = hits_a + 1
        if answered_b[index]["score"].get("function_correct"):
            hits_b = hits_b + 1
    if not common:
        return 0, 0.0, 0.0
    return len(common), round(hits_a / len(common), 4), round(hits_b / len(common), 4)


def timing_summary(values: list) -> tuple:
    """The median and the average of one timing column, or zeros when nothing was timed."""
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    middle = ordered[len(ordered) // 2]
    average = sum(ordered) / len(ordered)
    return round(middle, 2), round(average, 2)

# --- step 9: the report, saved and printed -----------------------------------------------------

def build_report(results: list, backend: str, llama_commit: str) -> str:
    """The four-row table, the paired table, the timings and the caveats, as markdown."""
    lines = []
    lines.append("# The two LFM2 models, untrained, beside the two Qwen rows")
    lines.append("")
    lines.append("Written by phase5/kaggle_cell_lfm2_gguf.py on " + time.strftime("%Y-%m-%d %H:%M") + ".")
    lines.append("")
    lines.append("Both LFM2 rows come from the Q4_K_M GGUF in llama.cpp's own server, so the chat template "
                 "stored in the GGUF is applied. Greedy decoding, 320 new tokens, the benchmark's prompt, "
                 "parser and scorer. Backend: " + backend + ". llama.cpp commit: " + llama_commit + ".")
    lines.append("")
    lines.append("## Each model on the cases it answered")
    lines.append("")
    lines.append(TABLE_HEADER)
    lines.append(TABLE_RULE)
    lines.append(copied_qwen_line(QWEN_UNTUNED))
    lines.append(copied_qwen_line(QWEN_ADAPTER))
    for result in results:
        if result["error"] and result["rows"]:
            lines.append(row_line(result["label"] + " (stopped early: " + result["error"][:90] + ")",
                                  result["rows"]))
        elif result["error"]:
            lines.append(failed_line(result, result["error"]))
        else:
            lines.append(row_line(result["label"], result["rows"]))
    lines.append("")
    lines.append("The two Qwen rows are copied from comparison.md and were not re-run here. The Qwen columns "
                 "score only the cases that run answered, so the two Qwen rows and the two LFM2 rows in this "
                 "table are each measured on their own answered set. Compare the paired table below, not these "
                 "columns, when the answered counts differ.")
    lines.append("")
    lines.append("## How each row ran")
    lines.append("")
    lines.append("| run | model file | backend | chat template | minutes | longest prompt read |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for result in results:
        if not result["rows"]:
            continue
        longest = max([row.get("prompt_tokens", 0) for row in result["rows"]] or [0])
        template = "jinja" if result["jinja"] else "plain"
        lines.append("| " + result["label"] + " | " + result["file"] + " | " + backend + " | " + template
                     + " | " + format(result["seconds"] / 60, ".1f") + " | " + str(longest) + " of "
                     + str(CONTEXT_TOKENS) + " tokens |")
    lines.append("")
    lines.append("Both servers were started with " + str(CONTEXT_TOKENS) + " tokens of context, so no prompt "
                 "had to be cut. The chat template is the one stored in the GGUF, applied by llama.cpp's own "
                 "server, so the same words the Qwen cells sent are wrapped the way LFM2 expects.")
    lines.append("")
    lines.append("## Paired: only the cases both runs answered")
    lines.append("")
    lines.append("| pair | cases | top-1 function, first run | top-1 function, second run |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| " + QWEN_UNTUNED["label"] + " vs " + QWEN_ADAPTER["label"] + " (from comparison.md) | "
                 + str(QWEN_PAIRED_CASES) + " | " + QWEN_PAIRED_UNTUNED + " | " + QWEN_PAIRED_ADAPTER + " |")
    if len(results) == 2 and not results[0]["error"] and not results[1]["error"]:
        count, first, second = paired_top1(results[0]["rows"], results[1]["rows"])
        lines.append("| " + results[0]["label"] + " vs " + results[1]["label"] + " (this run) | " + str(count)
                     + " | " + format(first, ".4f") + " | " + format(second, ".4f") + " |")
    lines.append("")
    lines.append("The Qwen pair is the 151 cases both Qwen runs answered. The LFM2 pair is the cases both LFM2 "
                 "runs answered, which is a different set, so the two rows of this table are not a four-way "
                 "comparison. A number from one row is never set against a number from the other unless the "
                 "case counts match.")
    lines.append("")
    lines.append("Cases are joined by their position in the eval file, not by name. The 162 eval cases carry "
                 "only 60 distinct module-and-function names, because one function holds several injected bugs, "
                 "so pairing two answer files by name would silently compare the wrong cases.")
    lines.append("")
    lines.append("## Speed, as the server reported it")
    lines.append("")
    lines.append("| run | backend | tokens a second, median | time to first token, median ms | cases timed |")
    lines.append("| --- | --- | --- | --- | --- |")
    for result in results:
        if not result["rows"]:
            lines.append("| " + result["label"] + " | " + backend + " | n/a | n/a | 0 |")
            continue
        speed, _average_speed = timing_summary(result["tokens_per_second"])
        first_ms, _average_first = timing_summary(result["first_token_ms"])
        lines.append("| " + result["label"] + " | " + backend + " | " + format(speed, ".2f") + " | "
                     + format(first_ms, ".1f") + " | " + str(len(result["first_token_ms"])) + " |")
    lines.append("")
    lines.append("Tokens a second is the server's own predicted_per_second for each case. Time to first token "
                 "is measured from the request to the first streamed piece, so it includes the prompt read.")
    lines.append("")
    lines.append("## What this does not say")
    lines.append("")
    lines.append("- No training of any kind is in these rows: no adapter, no fine-tune, no trainer.")
    lines.append("- The eval cases are injected bugs from four repos, with the module already given. A row here "
                 "does not say the model can search a repository or fix anything.")
    lines.append("- The Gemini row in comparison.md is a different model and stays reference only.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for result in results:
        if not result["error"]:
            lines.append("- " + result["answers"] + ": one record per case, with the reply and its timings.")
    lines.append("- " + RESULTS_NAME + ": the same numbers as this file, in JSON.")
    lines.append("")
    return "\n".join(lines)


def save_results(results: list, report: str) -> dict:
    """Write the small JSON beside the report, so the rows can be added to comparison.md later."""
    payload = {"created": time.strftime("%Y-%m-%d %H:%M"), "cases": EXPECTED_CASES,
               "models": [], "qwen_untuned": QWEN_UNTUNED, "qwen_adapter": QWEN_ADAPTER}
    for result in results:
        entry = {"label": result["label"], "repo": result["repo"], "file": result["file"],
                 "asked": result["asked"], "answered": count_status(result["rows"], "answered"),
                 "error": result["error"], "backend": result["backend"], "jinja": result["jinja"],
                 "seconds": result["seconds"], "answers": result["answers"]}
        for key in ["function_correct", "line_number_correct", "line_correct", "category_correct",
                    "valid_json"]:
            entry[key] = rate(answered_rows(result["rows"]), key)
        payload["models"].append(entry)
    with open(os.path.join(WORK_DIR, RESULTS_NAME), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with open(os.path.join(WORK_DIR, REPORT_NAME), "w", encoding="utf-8") as handle:
        handle.write(report)
    return payload

# --- one entry point ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("LFM2-1.2B and LFM2-2.6B, untrained, on the blamebench eval cases")
    print("measures: top-1 function, right line number, quote copied exactly, cause category, valid JSON,")
    print("          with answered and parse counts, tokens a second and time to first token")
    print("does not measure: any training effect, tool use, repo-wide search")
    print("=" * 78)
    backend = describe_machine()
    clone_harness()
    cases = load_eval_cases()
    check_prompt_hash(cases)
    llama_commit = clone_llama_cpp()
    binary = build_server(backend, LLAMA_BUILD_DIR)
    if not binary and backend == "cuda":
        print("the CUDA build failed, so this session falls back to a CPU build")
        print("WARNING: on the CPU these two models take hours instead of minutes. The rows are still valid,")
        print("but the speed columns describe a CPU, and the report says so.")
        backend = "cpu"
        binary = build_server(backend, LLAMA_BUILD_DIR + "-cpu")
    if not binary:
        raise SystemExit("llama-server did not build, so there is nothing to run the models on")
    print("llama-server built at", binary)
    results = []
    for model in MODELS:
        results.append(run_model(model, cases, binary, backend))
    report = build_report(results, backend, llama_commit)
    payload = save_results(results, report)
    print("")
    print(report)
    print("wrote", os.path.join(WORK_DIR, REPORT_NAME), "and", os.path.join(WORK_DIR, RESULTS_NAME))
    print("answered per model:", [(entry["label"], entry["answered"]) for entry in payload["models"]])


if __name__ == "__main__":
    main()
