"""Intake checks: is this repo worth injecting bugs into."""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path

from blamebench.config import MAX_FUNCTION_LINES, MIN_FUNCTION_LINES
from blamebench.mutate import function_line_count, module_functions

LICENSE_NAMES = ["LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "COPYING.md"]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "build", "dist", ".mypy_cache"}
MIN_FUNCTIONS = 40
MAX_SUITE_SECONDS = 120


def has_skipped_part(parts: tuple[str, ...]) -> bool:
    for part in parts:
        if part in SKIP_DIRS:
            return True
    return False


def source_modules(repo_dir: Path) -> list[Path]:
    modules = []
    for path in sorted(repo_dir.rglob("*.py")):
        parts = path.relative_to(repo_dir).parts
        if has_skipped_part(parts):
            continue
        if "tests" in parts or path.name.startswith("test_"):
            continue
        modules.append(path)
    return modules


def test_modules(repo_dir: Path) -> list[Path]:
    found = []
    for path in sorted(repo_dir.rglob("*.py")):
        parts = path.relative_to(repo_dir).parts
        if has_skipped_part(parts):
            continue
        if "tests" in parts or path.name.startswith("test_"):
            found.append(path)
    return found


def count_functions(repo_dir: Path) -> int:
    total = 0
    for path in source_modules(repo_dir):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for func in module_functions(tree):
            size = function_line_count(func)
            if MIN_FUNCTION_LINES <= size <= MAX_FUNCTION_LINES:
                total = total + 1
    return total


def find_license(repo_dir: Path) -> str | None:
    for name in LICENSE_NAMES:
        if (repo_dir / name).exists():
            return name
    return None


def time_test_suite(repo_dir: Path) -> tuple[float, int]:
    started = time.monotonic()
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=MAX_SUITE_SECONDS * 2,
        )
    except subprocess.TimeoutExpired:
        return (-1.0, -1)
    elapsed = time.monotonic() - started
    return (elapsed, done.returncode)


def check_repo(repo_dir: Path) -> dict:
    modules = source_modules(repo_dir)
    tests = test_modules(repo_dir)
    functions = count_functions(repo_dir)
    license_name = find_license(repo_dir)
    seconds, exit_code = time_test_suite(repo_dir)
    checks = []
    checks.append({"label": "source modules", "value": len(modules), "passed": len(modules) > 0})
    checks.append({"label": "test modules", "value": len(tests), "passed": len(tests) > 0})
    checks.append({"label": "functions 4 to 60 lines", "value": functions, "passed": functions >= MIN_FUNCTIONS})
    checks.append({"label": "license file", "value": license_name if license_name else "none", "passed": license_name is not None})
    if seconds < 0:
        checks.append({"label": "suite seconds", "value": "timeout", "passed": False})
    else:
        checks.append({"label": "suite seconds", "value": round(seconds, 1), "passed": seconds <= MAX_SUITE_SECONDS})
    checks.append({"label": "suite green", "value": exit_code, "passed": exit_code == 0})
    passed = True
    for check in checks:
        if not check["passed"]:
            passed = False
    return {"path": str(repo_dir), "passed": passed, "checks": checks}
