"""Measure a brain on real bug-fix commits, without running any test suite."""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
from pathlib import Path

from blamebench.prompt import build_static_prompt

FIX_WORDS = ("fix", "bug", "correct", "wrong", "regress", "crash", "error", "avoid", "handle")
MAX_SOURCE_LINES = 40
DISTRACTOR_FILES = 3
SEED = 42


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise RuntimeError("git failed: " + done.stderr.strip())
    return done.stdout


def package_files(repo: Path, package: str) -> list[str]:
    """Every .py file of the library itself, as repo-relative paths."""
    folder = repo / package
    if not folder.is_dir():
        raise ValueError("no package folder at " + str(folder))
    return sorted(str(path.relative_to(repo)).replace("\\", "/") for path in folder.rglob("*.py"))


def functions_in(repo: Path, relative: str) -> list[dict]:
    """Top-level functions with their line ranges, because a fix lands inside one."""
    source = (repo / relative).read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines()
    entries = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        entries.append({
            "path": relative,
            "name": node.name,
            "lineno": node.lineno,
            "end_lineno": node.end_lineno,
            "source": "\n".join(lines[node.lineno - 1:node.end_lineno]),
        })
    return entries


def changed_lines(repo: Path, sha: str) -> dict[str, list[int]]:
    """Line numbers in the parent commit that the fix touched, per file."""
    diff = git(repo, "diff", "-U0", sha + "^", sha, "--", "*.py")
    touched = {}
    current = ""
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:].strip()
            touched.setdefault(current, [])
            continue
        match = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if match is None or not current:
            continue
        start = int(match.group(1))
        count = int(match.group(2) or "1")
        for number in range(start, start + count):
            touched[current].append(number)
    return touched


def redact(report: str, names: list[str]) -> str:
    """Remove the library's own identifiers, or the report gives the answer away."""
    text = report
    for name in sorted(names, key=len, reverse=True):
        text = text.replace("`" + name + "()`", "a function")
        text = text.replace("`" + name + "`", "a function")
        text = re.sub(r"\b" + re.escape(name) + r"\b", "a function", text)
    text = text.replace("a function()", "a function")
    text = re.sub(r"a function/a function", "a function", text)
    text = re.sub(r"a function, a function", "a function", text)
    return re.sub(r"\s+", " ", text).strip()


def identifier_names(repo: Path, files: list[str]) -> list[str]:
    names = []
    for relative in files:
        names.append(Path(relative).stem)
        for entry in functions_in(repo, relative):
            names.append(entry["name"])
    return [name for name in names if len(name) > 3]


def case_from_commit(repo: Path, sha: str, package: str, files: list[str]) -> dict | None:
    subject = git(repo, "log", "-1", "--pretty=%s", sha).strip()
    touched = changed_lines(repo, sha)
    source_touched = [path for path in touched if path.startswith(package) and path in files]
    if len(source_touched) != 1:
        return None
    true_path = source_touched[0]
    numbers = touched[true_path]
    entries = functions_in(repo, true_path)
    true_functions = [entry for entry in entries if any(entry["lineno"] <= n <= entry["end_lineno"] for n in numbers)]
    if len(true_functions) != 1:
        return None
    true_function = true_functions[0]
    others = [path for path in files if path != true_path]
    random.Random(SEED + int(sha[:6], 16)).shuffle(others)
    candidates = [true_function]
    for path in others[:DISTRACTOR_FILES]:
        entries_here = functions_in(repo, path)
        if entries_here:
            candidates.append(entries_here[0])
    random.Random(SEED + int(sha[:6], 16)).shuffle(candidates)
    report = redact(subject, identifier_names(repo, files))
    return {
        "repo": repo.name,
        "commit": sha,
        "report": report,
        "package": package,
        "candidates": candidates,
        "true_path": true_path,
        "true_function": true_function["name"],
        "true_lines": numbers,
        "prompt": build_static_prompt(report, candidates),
    }


def case_identity(case: dict) -> tuple[str, str, str]:
    """The same fix can appear twice in a history; the symptom words tell them apart."""
    words = re.sub(r"[`#()0-9]", "", case["report"]).lower()
    return (case["true_path"], case["true_function"], re.sub(r"\s+", " ", words).strip())


def build_cases(repo: Path, package: str, limit: int) -> list[dict]:
    files = package_files(repo, package)
    log = git(repo, "log", "--pretty=%H|%s", "-300").splitlines()
    cases = []
    for line in log:
        sha, subject = line.split("|", 1)
        if not any(word in subject.lower() for word in FIX_WORDS):
            continue
        names = git(repo, "show", "--pretty=format:", "--name-only", sha).split()
        if not any(name.startswith("tests/") for name in names):
            continue
        case = case_from_commit(repo, sha, package, files)
        if case is None:
            continue
        seen = [case_identity(item) for item in cases]
        if case_identity(case) in seen:
            continue
        cases.append(case)
        if len(cases) >= limit:
            break
    return cases


def write_cases(path: Path, cases: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")
    return len(cases)


def read_cases(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def trivial_baselines(cases: list[dict]) -> dict:
    """What always answering the first candidate, or the most common function, scores."""
    if not cases:
        return {"first_candidate_file": 0.0, "first_candidate_function": 0.0, "most_common_function": 0.0}
    first_file = 0
    first_function = 0
    counts = {}
    for case in cases:
        first = case["candidates"][0]
        if first["path"] == case["true_path"]:
            first_file = first_file + 1
        if first["path"] == case["true_path"] and first["name"] == case["true_function"]:
            first_function = first_function + 1
        key = case["true_path"] + "::" + case["true_function"]
        counts[key] = counts.get(key, 0) + 1
    return {
        "first_candidate_file": round(first_file / len(cases), 4),
        "first_candidate_function": round(first_function / len(cases), 4),
        "most_common_function": round(max(counts.values()) / len(cases), 4),
    }


def score_answer(answer: dict, case: dict) -> dict:
    named = str(answer.get("suspect_function", "")).strip()
    path = named.split("::")[0] if "::" in named else ""
    function = named.split("::")[-1] if "::" in named else named
    return {
        "file_correct": path == case["true_path"],
        "function_correct": path == case["true_path"] and function == case["true_function"],
        "named": named,
    }


def run_cases(cases: list[dict], brain_fn) -> list[dict]:
    rows = []
    for case in cases:
        row = {"case": case, "answer": {}, "error": ""}
        try:
            row["answer"] = brain_fn(case["prompt"])
            row["score"] = score_answer(row["answer"], case)
        except (ValueError, RuntimeError) as error:
            row["error"] = str(error)
            row["score"] = {"file_correct": False, "function_correct": False, "named": ""}
        rows.append(row)
    return rows


def results_markdown(rows: list[dict], label: str) -> str:
    total = len(rows)
    files = sum(1 for row in rows if row["score"]["file_correct"])
    functions = sum(1 for row in rows if row["score"]["function_correct"])
    lines = []
    lines.append("# real bug cases: " + label)
    lines.append("")
    lines.append("cases run: " + str(total))
    lines.append("")
    lines.append("| metric | correct | of |")
    lines.append("| --- | --- | --- |")
    lines.append("| file | " + str(files) + " | " + str(total) + " |")
    lines.append("| function | " + str(functions) + " | " + str(total) + " |")
    lines.append("")
    baselines = trivial_baselines([row["case"] for row in rows])
    lines.append("| baseline | value |")
    lines.append("| --- | --- |")
    lines.append("| always the first candidate, file | " + str(baselines["first_candidate_file"]) + " |")
    lines.append("| always the first candidate, function | " + str(baselines["first_candidate_function"]) + " |")
    lines.append("| always the most common function | " + str(baselines["most_common_function"]) + " |")
    lines.append("")
    lines.append("## every case")
    lines.append("")
    for row in rows:
        case = row["case"]
        mark = "right" if row["score"]["function_correct"] else ("file only" if row["score"]["file_correct"] else "wrong")
        lines.append("### " + case["commit"][:10] + " " + mark)
        lines.append("")
        lines.append("report: " + case["report"])
        lines.append("")
        lines.append("truth: " + case["true_path"] + "::" + case["true_function"] + " (lines " + str(case["true_lines"]) + ")")
        lines.append("")
        lines.append("answer: " + str(row["answer"]))
        if row["error"]:
            lines.append("")
            lines.append("error: " + row["error"])
        lines.append("")
    return "\n".join(lines)
