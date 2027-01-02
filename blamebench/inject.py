"""Apply one mutation at a time in a scratch copy, and keep the cases that break a test."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from blamebench.config import (
    CAUSE_CATEGORIES,
    CAUSE_TO_CHANGE,
    MAX_FUNCTION_LINES,
    MIN_FUNCTION_LINES,
    SEED,
)
from blamebench.mutate import (
    function_line_count,
    function_source,
    module_functions,
    mutate_function,
)

PYTEST_ARGS = ["-q", "--tb=short", "-rf", "-p", "no:cacheprovider"]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "build", "dist", "data", ".mypy_cache"}


@dataclass
class PytestRun:
    exit_code: int
    output: str
    failed_ids: list[str]
    timed_out: bool


def decode(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def parse_failed_ids(output: str) -> list[str]:
    ids = []
    for line in output.splitlines():
        if not line.startswith("FAILED "):
            continue
        parts = line.split(" ")
        if len(parts) > 1 and parts[1] not in ids:
            ids.append(parts[1])
    return ids


def failure_block(output: str, test_id: str) -> str:
    """The traceback block pytest printed for one test, or an empty string."""
    name = test_id.rsplit("::", 1)[-1].split("[", 1)[0]
    lines = output.splitlines()
    start = -1
    for position, line in enumerate(lines):
        if line.startswith("___") and name in line:
            start = position
    if start < 0:
        return ""
    picked = []
    for line in lines[start + 1:]:
        if line.startswith("___") or line.startswith("==="):
            break
        picked.append(line)
    return "\n".join(picked)


def failed_line(output: str, test_id: str) -> str:
    for line in output.splitlines():
        if line.startswith("FAILED " + test_id):
            return line.strip()
    return ""


def parse_exception_type(output: str, test_id: str) -> str:
    block = failure_block(output, test_id)
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("E "):
            continue
        head = stripped[2:].split(":", 1)[0].strip()
        if head.endswith("Error") or head.endswith("Exception"):
            return head
    if "assert" in block:
        return "assertion"
    line = failed_line(output, test_id)
    if " - " in line:
        return line.split(" - ", 1)[1].split(":", 1)[0].strip()
    return "unknown"


def short_summary(output: str, test_id: str) -> str:
    """The two lines a reader needs: which test failed, and what it expected."""
    picked = []
    line = failed_line(output, test_id)
    if line:
        picked.append(line)
    for part in failure_block(output, test_id).splitlines():
        stripped = part.strip()
        if stripped.startswith("E "):
            picked.append(stripped)
    if not picked:
        return "no summary"
    return "\n".join(picked[:3])[:400]


def run_pytest(repo_dir: Path, timeout_s: int) -> PytestRun:
    command = [sys.executable, "-m", "pytest", *PYTEST_ARGS]
    try:
        done = subprocess.run(command, cwd=str(repo_dir), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as error:
        return PytestRun(exit_code=-1, output=decode(error.stdout), failed_ids=[], timed_out=True)
    output = done.stdout + done.stderr
    return PytestRun(exit_code=done.returncode, output=output, failed_ids=parse_failed_ids(done.stdout), timed_out=False)


def has_skipped_part(parts: tuple[str, ...]) -> bool:
    for part in parts:
        if part in SKIP_DIRS:
            return True
    return False


def python_modules(repo_dir: Path) -> list[Path]:
    modules = []
    for path in sorted(repo_dir.rglob("*.py")):
        parts = path.relative_to(repo_dir).parts
        if has_skipped_part(parts):
            continue
        if "tests" in parts or path.name.startswith("test_"):
            continue
        modules.append(path)
    return modules


def module_path_for(repo_dir: Path, path: Path) -> str:
    return str(path.relative_to(repo_dir)).replace("\\", "/")


def repo_commit(repo_dir: Path) -> str:
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if done.returncode != 0:
        return "unknown"
    return done.stdout.strip()


def eligible_functions(source: str) -> list[ast.FunctionDef]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    keep = []
    for func in module_functions(tree):
        size = function_line_count(func)
        if size < MIN_FUNCTION_LINES or size > MAX_FUNCTION_LINES:
            continue
        keep.append(func)
    return keep


def candidate_list(relative: str, source: str, functions: list[ast.FunctionDef], true_name: str, limit: int) -> list[dict]:
    """Up to five functions from the same module, with the true one inside the window."""
    entries = []
    for func in functions:
        entries.append(
            {
                "path": relative,
                "name": func.name,
                "lineno": func.lineno,
                "end_lineno": func.end_lineno,
                "source": function_source(source, func),
            }
        )
    index = 0
    for position, entry in enumerate(entries):
        if entry["name"] == true_name:
            index = position
    start = index - 2
    if start < 0:
        start = 0
    if start + limit > len(entries):
        start = len(entries) - limit
    if start < 0:
        start = 0
    window = []
    for entry in entries[start:start + limit]:
        window.append(entry)
    return window


def build_case(
    repo_name: str,
    commit: str,
    relative: str,
    mutation,
    candidates: list[dict],
    function_before: str,
    test_id: str,
    exception_type: str,
    traceback_text: str,
    summary: str,
) -> dict:
    return {
        "repo": repo_name,
        "commit": commit,
        "module": relative,
        "function": mutation.function_name,
        "kind": mutation.kind,
        "change_type": CAUSE_TO_CHANGE[mutation.kind],
        "line": mutation.line,
        "line_before": mutation.line_before,
        "line_after": mutation.line_after,
        "old_text": mutation.old_text,
        "new_text": mutation.new_text,
        "failing_test": test_id,
        "exception_type": exception_type,
        "short_summary": summary,
        "traceback": traceback_text[-4000:],
        "function_before": function_before,
        "candidates": candidates,
        "seed": SEED,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def reject_row(module: str, function: str, kind: str, reason: str) -> dict:
    return {"module": module, "function": function, "kind": kind, "reason": reason}


def funnel_summary(tried: int, cases: list[dict], rejected: list[dict]) -> dict:
    reasons = {}
    for row in rejected:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    return {
        "mutants_tried": tried,
        "kept": len(cases),
        "dropped": len(rejected),
        "drop_reasons": reasons,
    }


def inject_repo(repo_dir: Path, repo_name: str, limit: int, timeout_s: int) -> dict:
    """Copy the repo, mutate it one function at a time, and keep what breaks a test."""
    if not repo_dir.exists():
        raise FileNotFoundError("no repo at " + str(repo_dir))
    commit = repo_commit(repo_dir)
    scratch = Path(tempfile.mkdtemp(prefix="blamebench-"))
    try:
        shutil.copytree(repo_dir, scratch, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*SKIP_DIRS))
        baseline = run_pytest(scratch, timeout_s)
        if baseline.timed_out:
            raise RuntimeError("the baseline run hit the timeout")
        if baseline.exit_code != 0:
            raise RuntimeError("the baseline is not green, fix the repo before injecting")
        baseline_failed = set(baseline.failed_ids)
        cases = []
        rejected = []
        tried = 0
        for module_path in python_modules(scratch):
            if len(cases) >= limit:
                break
            original = module_path.read_text(encoding="utf-8")
            relative = module_path_for(scratch, module_path)
            functions = eligible_functions(original)
            if not functions:
                continue
            for func in functions:
                if len(cases) >= limit:
                    break
                before_text = function_source(original, func)
                for kind in CAUSE_CATEGORIES:
                    if len(cases) >= limit:
                        break
                    tried = tried + 1
                    mutation = mutate_function(original, kind, func.name)
                    if mutation is None:
                        rejected.append(reject_row(relative, func.name, kind, "no_eligible_node"))
                        continue
                    module_path.write_text(mutation.source, encoding="utf-8")
                    run = run_pytest(scratch, timeout_s)
                    kept_failures = []
                    for test_id in run.failed_ids:
                        if test_id not in baseline_failed:
                            kept_failures.append(test_id)
                    detail_output = ""
                    exception_type = "unknown"
                    if kept_failures:
                        detail_output = failure_block(run.output, kept_failures[0])
                        exception_type = parse_exception_type(run.output, kept_failures[0])
                        if not detail_output:
                            detail_output = run.output[-4000:]
                    module_path.write_text(original, encoding="utf-8")
                    if run.timed_out:
                        rejected.append(reject_row(relative, func.name, kind, "timeout"))
                        continue
                    if run.exit_code == 0:
                        rejected.append(reject_row(relative, func.name, kind, "no_test_changes"))
                        continue
                    if not kept_failures:
                        rejected.append(reject_row(relative, func.name, kind, "no_new_failure"))
                        continue
                    candidates = candidate_list(relative, original, functions, func.name, 5)
                    summary = short_summary(run.output, kept_failures[0])
                    cases.append(
                        build_case(
                            repo_name,
                            commit,
                            relative,
                            mutation,
                            candidates,
                            before_text,
                            kept_failures[0],
                            exception_type,
                            detail_output,
                            summary,
                        )
                    )
        return {"cases": cases, "rejected": rejected, "funnel": funnel_summary(tried, cases, rejected)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
