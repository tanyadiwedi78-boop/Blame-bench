# Blame-bench Phase 5, cell B: how well does LFM2.5-2.6B do before any training?
#
# WHAT THIS MEASURES
#   LiquidAI/LFM2.5-2.6B, untuned, on the same 162 eval cases the Qwen cell asked.
#   Same prompt text, same five-key answer contract, same parser, same scorer, same greedy decoding.
#   It reports top-1 function, right line number, quote copied exactly, cause category and valid JSON,
#   each with a 95% Wilson interval, with the parse rate and the replies that hit the token cap beside them.
#
# WHAT THIS DOES NOT MEASURE
#   No training and no adapter: the Qwen adapter was trained on Qwen's weights, so it cannot load here.
#   This row answers one question, "is the newer small model better than Qwen before either is trained".
#   No tool use: blamebench is one call with no tools, so there is no tool-use number in this row.
#   Not a graph-versus-vector number, and never a replacement for the Gemini reference row.
#   It does not touch the Qwen rows: this cell only appends its own block to comparison.md.
#
# THREE THINGS THAT DIFFER FROM THE QWEN CELL, ON PURPOSE
#   1. The prompt goes through the model's own chat template, the way the corrected Qwen cell wraps
#      its prompt. Feeding a post-trained model the raw benchmark text is what broke parsing before.
#      The template wraps the same words, so the question itself is unchanged.
#   2. LFM2.5 always thinks first: its chat template opens the reply with a think tag. So the token
#      cap is 1024, not 320, or the thinking would eat the JSON. The cap, and how many replies ran
#      into it, are printed and written into the notes under the row.
#   3. It is loaded in 4-bit, like the corrected Qwen cell, so one T4 is enough and nothing trains.
#
# BEFORE YOU RUN
#   Upload eval_own.jsonl as a Kaggle dataset and add it to this notebook. Accelerator GPU T4 x1,
#   Internet on. If you also upload the comparison.md from the Qwen run, this cell copies it into
#   /kaggle/working and appends its block at the end, leaving every row above it exactly as it was.

import gc
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from importlib.metadata import PackageNotFoundError, version as package_version

# --- the model, the files, the two caps -------------------------------------------------------

MODEL_ID = "LiquidAI/LFM2.5-2.6B"
MODEL_LABEL = "LFM2.5-2.6B (untuned, 4-bit)"
LICENCE = "LFM Open License v1.0 (license_name: lfm1.0 on the model card)"
WORK_DIR = "/kaggle/working"
COMPARISON_NAME = "comparison.md"
ANSWERS_NAME = "answers_lfm.jsonl"
TRANSFORMERS_MAJOR_NEEDED = 5
MAX_INPUT_TOKENS = 4096
# LFM2.5 always thinks before it answers, so the cap has to hold the thinking and the JSON both.
MAX_NEW_TOKENS = 1024
EXPECTED_CASES = 162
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

# --- the libraries, loaded after a version check ----------------------------------------------

def check_transformers() -> str:
    """LFM2.5's tokenizer is a transformers 5 class, so 5.x has to be installed before it is imported."""
    try:
        installed = package_version("transformers")
    except PackageNotFoundError:
        installed = ""
    print("transformers installed:", installed or "none")
    if installed and int(installed.split(".")[0]) >= TRANSFORMERS_MAJOR_NEEDED:
        return installed
    wanted = "transformers>=" + str(TRANSFORMERS_MAJOR_NEEDED) + ".0.0"
    print("installing", wanted, "because LFM2.5's tokenizer is not in transformers 4.x")
    result = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", wanted])
    if result != 0:
        raise SystemExit("pip could not install " + wanted + "; turn Internet on and run this cell again")
    print("transformers now:", package_version("transformers"))
    return package_version("transformers")


check_transformers()

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# A session that already imported transformers 4.x keeps that copy even after the install above.
if int(transformers.__version__.split(".")[0]) < TRANSFORMERS_MAJOR_NEEDED:
    raise SystemExit("this session is running transformers " + transformers.__version__
                     + ", which is too old for LFM2.5. Restart the session and run this cell first.")

# --- files and cases --------------------------------------------------------------------------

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

# --- the reply parser, the same one the Qwen rows used -----------------------------------------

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

# --- the scorer, the same one the Qwen rows used ------------------------------------------------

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

# --- the model on the T4 ----------------------------------------------------------------------

def load_model():
    """The model in 4-bit, with its own tokenizer, ready to answer one prompt at a time."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # If a prompt ever runs past the limit, keep the end: the candidate functions matter more than the rules.
    tokenizer.truncation_side = "left"
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        # The T4 is Turing: fp16 compute, not bf16, which it cannot run.
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quant_config, device_map={"": 0})
    model.eval()
    return model, tokenizer


def over_limit(tokenizer, prompt: str) -> bool:
    """Whether this prompt is longer than the model is allowed to read, which is printed rather than hidden."""
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > MAX_INPUT_TOKENS


def generate(model, tokenizer, prompt: str):
    """One greedy reply to one prompt, plus whether the reply ran into the token cap."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    hit_cap = int(new_tokens.shape[0]) >= MAX_NEW_TOKENS
    return text, hit_cap


def run_eval(model, tokenizer, cases: list, answer_path: str) -> list:
    """Ask the model every case once, in order, and write one record per case as it goes."""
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
            text, hit_cap = generate(model, tokenizer, prompts[index])
            answer = parse_answer(text)
            status = parse_status(answer)
            score = score_answer(answer, case)
            # Valid JSON means a complete five-key object, so a parsed object of another shape cannot pass as one.
            score["valid_json"] = status == "answered"
            row = {"i": index, "case": case["module"] + "::" + case["function"], "answer": answer,
                   "parse": status, "score": score, "hit_token_cap": hit_cap,
                   "finished_thinking": "</think>" in text, "reply": text[:300]}
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            if (index + 1) % 20 == 0:
                print("scored", index + 1, "of", len(cases))
    return rows


def free_gpu() -> None:
    """Let go of the model's GPU memory so the next cell in this session can use it."""
    torch.cuda.empty_cache()
    used = torch.cuda.memory_allocated() / 1024 ** 3
    print("gpu memory still in use:", format(used, ".2f"), "GiB")

# --- the row, appended under the Qwen rows -----------------------------------------------------

def row_line(rows: list) -> str:
    """One table row: the parse numbers first, then every accuracy column with its interval."""
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    return ("| " + MODEL_LABEL + " | " + str(asked) + " | " + str(answered) + " | " + format(parse_rate, ".4f")
            + " | " + str(cap_hits) + " | " + str(count_status(rows, "no_json"))
            + " | " + str(count_status(rows, "missing_keys")) + " | " + metric_cells(rows) + " |")


def append_to_comparison(rows: list) -> str:
    """Add this run's row to comparison.md, appending only, so nothing already in it is rewritten."""
    uploaded = find_one([COMPARISON_NAME], required=False)
    target = os.path.join(WORK_DIR, COMPARISON_NAME)
    if uploaded:
        # Copied, never edited in place: /kaggle/input is read-only, and the Qwen rows must stay as they are.
        shutil.copyfile(uploaded, target)
        print("existing comparison copied from", uploaded)
    elif os.path.exists(target):
        print("using the comparison.md already in", WORK_DIR)
    else:
        print("no comparison.md found, so a new one starts with this cell's row only")
    existing = ""
    if os.path.exists(target):
        existing = open(target, encoding="utf-8").read()
    if "## " + MODEL_LABEL in existing:
        print("this file already carries a", MODEL_LABEL, "block, so nothing is appended again")
        return target
    asked = len(rows)
    answered = count_status(rows, "answered")
    parse_rate = 0.0 if asked == 0 else answered / asked
    cap_hits = sum(1 for row in rows if row.get("hit_token_cap"))
    thought = sum(1 for row in rows if row.get("finished_thinking"))
    lines = []
    lines.append("")
    lines.append("## " + MODEL_LABEL + ", added " + date.today().isoformat())
    lines.append("")
    lines.append("Same 162 cases, same prompt text, same parser, same scorer, same greedy decoding. "
                 "No training and no adapter: this is the model as published.")
    lines.append("")
    lines.append("| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys "
                 "| top-1 function | right line number | quote copied exactly | cause category | valid JSON |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    lines.append(row_line(rows))
    lines.append("")
    lines.append("Parse rate " + format(parse_rate, ".4f") + ": " + str(answered) + " of " + str(asked)
                 + " replies were a complete five-key object. Counted on their own: "
                 + str(count_status(rows, "no_json")) + " with no JSON, "
                 + str(count_status(rows, "missing_keys")) + " with keys missing.")
    lines.append("")
    lines.append("Decoding: greedy, the model's own chat template, 4-bit nf4, " + str(MAX_NEW_TOKENS)
                 + " new tokens. Replies that ran into that cap: " + str(cap_hits) + " of " + str(asked)
                 + ". A reply cut by the cap loses its JSON, which shows in the parse counts above, "
                 "not in the accuracy columns.")
    lines.append("")
    lines.append("Replies that finished a thinking block: " + str(thought) + " of " + str(asked)
                 + ". LFM2.5 always thinks before it answers, so its reasoning sits in the same reply the parser reads.")
    lines.append("")
    lines.append("Liquid's model card says this model is built for agentic work and is not recommended for coding "
                 "or knowledge-heavy tasks, which is worth remembering when the row is read out loud.")
    with open(target, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return target

# --- one entry point --------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("LFM2.5-2.6B, untuned, on the blamebench eval cases")
    print("measures: top-1 function, right line number, quote copied exactly, cause category, valid JSON,")
    print("          plus answered and parse counts, each with a 95% interval")
    print("does not measure: training effect, tool use, graph-versus-vector, Gemini parity")
    print("=" * 78)
    print("model:", MODEL_ID)
    print("licence:", LICENCE)
    print("transformers:", transformers.__version__)
    try:
        print("bitsandbytes:", package_version("bitsandbytes"))
    except PackageNotFoundError:
        print("bitsandbytes: not installed, and the 4-bit load needs it")
    eval_file = find_one(["eval_own.jsonl", "eval.jsonl"])
    print("eval cases from", eval_file)
    cases = read_jsonl(eval_file)
    print("eval cases", len(cases))
    if len(cases) != EXPECTED_CASES:
        raise SystemExit("expected " + str(EXPECTED_CASES) + " eval cases, found " + str(len(cases)))
    first_hash = hashlib.sha256(build_prompt(cases[0]).encode("utf-8")).hexdigest()
    print("prompt hash of case 1, before the chat template:", first_hash)
    if first_hash != PROMPT_SHA256:
        raise SystemExit("the prompt no longer matches the benchmark's prompt, so this run would not be comparable")
    model, tokenizer = load_model()
    answer_path = os.path.join(WORK_DIR, ANSWERS_NAME)
    print("step 1: scoring the untuned model on", len(cases), "cases")
    rows = run_eval(model, tokenizer, cases, answer_path)
    print("answered", count_status(rows, "answered"), "| no JSON", count_status(rows, "no_json"),
          "| missing keys", count_status(rows, "missing_keys"))
    if count_status(rows, "answered") < len(rows) // 2:
        print("WARNING: more than half the replies were not a complete five-key answer. Read the replies in",
              answer_path, "before trusting anything below.")
    print("step 2: appending the row")
    target = append_to_comparison(rows)
    print("")
    print(open(target, encoding="utf-8").read())
    print("wrote", target, "and", answer_path)
    print("step 3: freeing the GPU")
    del model
    gc.collect()
    free_gpu()


if __name__ == "__main__":
    main()
