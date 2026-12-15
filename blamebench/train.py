"""Turn injected cases into prompt and answer pairs a fine-tune can read."""

from __future__ import annotations

import json
from pathlib import Path

from blamebench.config import CAUSE_CATEGORIES, CAUSE_TO_CHANGE
from blamebench.prompt import build_prompt

# The injector made the case, so the label is certain by construction.
CONFIDENCE_WHEN_KNOWN = 1.0


def case_key(case: dict) -> str:
    return str(case.get("repo", "")) + "::" + str(case.get("module", "")) + "::" + str(case.get("function", ""))


def label_problem(case: dict) -> str:
    """Why this case cannot be labelled, or an empty string when it can."""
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
    line_after = str(case.get("line_after", "")).strip()
    if not line_after:
        return "no line_after text"
    if line_after == str(case.get("line_before", "")).strip():
        return "line_after is the same as line_before"
    if not case.get("candidates"):
        return "no candidate functions"
    if not case.get("failing_test") or not case.get("traceback"):
        return "no failing test or traceback"
    return ""


def build_label(case: dict) -> dict:
    """The five contract keys, every one of them known from the injector's record."""
    return {
        "cause_category": case["kind"],
        "suspect_function": case["module"] + "::" + case["function"],
        "evidence_line": case["module"] + ":" + str(case["line"]) + ": " + case["line_after"].strip(),
        "change_type": case["change_type"],
        "confidence": CONFIDENCE_WHEN_KNOWN,
    }


def build_pair(case: dict) -> dict:
    prompt = build_prompt(case["failing_test"], case["short_summary"], case["traceback"], case["candidates"])
    return {"prompt": prompt, "answer": build_label(case)}


def build_pairs(cases: list[dict]) -> dict:
    pairs = []
    refused = []
    reasons = {}
    for case in cases:
        problem = label_problem(case)
        if problem:
            refused.append({"case": case_key(case), "reason": problem})
            reasons[problem] = reasons.get(problem, 0) + 1
            continue
        pairs.append(build_pair(case))
    return {"pairs": pairs, "refused": refused, "refused_reasons": reasons}


def write_pairs(path: Path, pairs: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, sort_keys=True) + "\n")
    return len(pairs)


def summary(cases: list[dict], result: dict, out_path: str) -> str:
    lines = []
    lines.append("cases read: " + str(len(cases)))
    lines.append("pairs written: " + str(len(result["pairs"])))
    lines.append("cases refused: " + str(len(result["refused"])))
    for reason in sorted(result["refused_reasons"]):
        lines.append("  " + reason + ": " + str(result["refused_reasons"][reason]))
    lines.append("wrote " + str(len(result["pairs"])) + " pairs to " + out_path)
    return "\n".join(lines)
