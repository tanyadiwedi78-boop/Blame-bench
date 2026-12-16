"""SWE-bench Lite cases: a real issue, the file it was fixed in, nothing executed."""

from __future__ import annotations

import ast
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "SWE-bench/SWE-bench_Lite"
RAW_URL = "https://raw.githubusercontent.com"
TREE_URL = "https://api.github.com/repos"
DISTRACTOR_FILES = 3
SEED = 42
MIN_REPORT_CHARS = 200
SECURITY_WORDS = (
    "cve",
    "vulnerab",
    "security",
    "xss",
    "csrf",
    "injection",
    "exploit",
    "sanitiz",
    "traversal",
    "denial of service",
    "escaping",
)


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "blamebench"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "blamebench"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def fetch_rows(split: str) -> list[dict]:
    """All rows of the split, in dataset order, which is the order the rule uses."""
    rows = []
    offset = 0
    while True:
        url = ROWS_URL + "?dataset=" + DATASET + "&config=default&split=" + split + "&offset=" + str(offset) + "&length=100"
        payload = fetch_json(url)
        batch = payload.get("rows", [])
        if not batch:
            return rows
        rows.extend(item["row"] for item in batch)
        offset = offset + len(batch)


def patch_files(patch: str) -> list[str]:
    return re.findall(r"^diff --git a/(\S+) b/", patch, re.M)


def old_side_lines(patch: str) -> dict[str, list[int]]:
    """Line numbers in the base commit that the fix touched."""
    touched = {}
    current = ""
    for line in patch.splitlines():
        if line.startswith("--- a/"):
            current = line[6:].strip()
            touched.setdefault(current, [])
            continue
        match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if match is None or not current:
            continue
        start = int(match.group(1))
        count = int(match.group(2) or "1")
        for number in range(start, start + count):
            touched[current].append(number)
    return touched


def function_spans(source: str) -> list[dict]:
    """Top-level functions and methods, a method named Class.method."""
    tree = ast.parse(source)
    spans = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append({"name": node.name, "lineno": node.lineno, "end_lineno": node.end_lineno})
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spans.append({"name": node.name + "." + child.name, "lineno": child.lineno, "end_lineno": child.end_lineno})
    return spans


SOURCES = {}


def source_at(repo: str, sha: str, path: str) -> str | None:
    """Cached fetch, because a case and its distractors often share files."""
    key = (repo, sha, path)
    if key in SOURCES:
        return SOURCES[key]
    try:
        text = fetch_text(RAW_URL + "/" + repo + "/" + sha + "/" + path)
    except Exception:
        text = None
    SOURCES[key] = text
    return text


def prefetch(rows: list[dict], distractors: dict[str, list[str]], workers: int) -> None:
    """Pull every source a case might need, in parallel, before the build."""
    wanted = []
    for row in rows:
        for path in patch_files(row.get("patch") or ""):
            wanted.append((row["repo"], row["base_commit"], path))
        for path in distractors.get(row["repo"], [])[:DISTRACTOR_FILES]:
            wanted.append((row["repo"], row["base_commit"], path))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda item: source_at(*item), wanted))


def distractor_paths(rows: list[dict]) -> dict[str, list[str]]:
    """Files other bugs in the same project were fixed in, used as distractors."""
    by_repo = {}
    for row in rows:
        paths = by_repo.setdefault(row["repo"], [])
        for path in patch_files(row.get("patch") or ""):
            if not path.endswith(".py"):
                continue
            if "/test" in path or path.startswith("test"):
                continue
            if path not in paths:
                paths.append(path)
    for repo in by_repo:
        by_repo[repo] = sorted(by_repo[repo])
    return by_repo


def is_security(row: dict) -> bool:
    text = (row.get("problem_statement") or "").lower()
    for word in SECURITY_WORDS:
        if word in text:
            return True
    return False


def case_from_row(row: dict, distractors: list[str]) -> dict | None:
    patch = row.get("patch") or ""
    files = patch_files(patch)
    if len(files) != 1:
        return None
    gold = files[0]
    if not gold.endswith(".py") or "/test" in gold or gold.startswith("tests/"):
        return None
    report = row.get("problem_statement") or ""
    if len(report) < MIN_REPORT_CHARS:
        return None
    touched = old_side_lines(patch)
    numbers = touched.get(gold, [])
    if not numbers:
        return None
    source = source_at(row["repo"], row["base_commit"], gold)
    if source is None:
        return None
    try:
        spans = function_spans(source)
    except SyntaxError:
        return None
    inside = [span for span in spans if any(span["lineno"] <= n <= span["end_lineno"] for n in numbers)]
    if len(inside) != 1:
        return None
    candidates = [{"path": gold, "name": inside[0]["name"]}]
    for path in distractors:
        if path == gold:
            continue
        other_source = source_at(row["repo"], row["base_commit"], path)
        if other_source is None:
            continue
        try:
            other = function_spans(other_source)
        except SyntaxError:
            continue
        if not other:
            continue
        candidates.append({"path": path, "name": other[0]["name"]})
        if len(candidates) > DISTRACTOR_FILES:
            break
    if len(candidates) < 2:
        return None
    random.Random(SEED + sum(ord(ch) for ch in row["instance_id"])).shuffle(candidates)
    return {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "created_at": row["created_at"],
        "report": report,
        "gold_file": gold,
        "gold_function": inside[0]["name"],
        "gold_lines": numbers,
        "candidates": candidates,
    }


def build_cases(limit: int, skip_security: bool) -> dict:
    rows = fetch_rows("test")
    cases = []
    skipped = {"multi_file": 0, "no_function": 0, "short_report": 0, "security": 0}
    cache = distractor_paths(rows)
    prefetch(rows, cache, 16)
    for row in rows:
        if skip_security and is_security(row):
            skipped["security"] = skipped["security"] + 1
            continue
        repo = row["repo"]
        case = case_from_row(row, cache.get(repo, []))
        if case is None:
            files = patch_files(row.get("patch") or "")
            if len(files) != 1:
                skipped["multi_file"] = skipped["multi_file"] + 1
            elif len(row.get("problem_statement") or "") < MIN_REPORT_CHARS:
                skipped["short_report"] = skipped["short_report"] + 1
            else:
                skipped["no_function"] = skipped["no_function"] + 1
            continue
        cases.append(case)
        if len(cases) >= limit:
            break
    return {"cases": cases, "skipped": skipped, "rows": len(rows)}


def write_cases(path: Path, cases: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")
    return len(cases)


def read_cases(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
