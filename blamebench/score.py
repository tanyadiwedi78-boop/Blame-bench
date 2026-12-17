"""Compare one answer with the ground truth the injector recorded."""

from __future__ import annotations

import re

EVIDENCE_PATTERN = re.compile(r"^(?P<path>.+?):(?P<line>\d+):\s*(?P<text>.*)$")


def parse_evidence_line(value: object) -> tuple[str, int, str] | None:
    if not isinstance(value, str):
        return None
    match = EVIDENCE_PATTERN.match(value.strip())
    if match is None:
        return None
    return (match.group("path").strip(), int(match.group("line")), match.group("text").strip())


def expected_function(case: dict) -> str:
    return case["module"] + "::" + case["function"]


def score_answer(answer: dict, case: dict) -> dict:
    function_ok = str(answer.get("suspect_function", "")).strip() == expected_function(case)
    parsed = parse_evidence_line(answer.get("evidence_line", ""))
    line_ok = False
    number_ok = False
    if parsed is not None:
        path, number, text = parsed
        number_ok = number == case["line"]
        line_ok = number_ok and text == case["line_before"].strip()
    category_ok = answer.get("cause_category") == case["kind"]
    change_ok = answer.get("change_type") == case["change_type"]
    confidence = answer.get("confidence")
    confidence_ok = isinstance(confidence, (int, float)) and 0.0 <= float(confidence) <= 1.0
    return {
        "valid_json": True,
        "function_correct": function_ok,
        "line_number_correct": number_ok,
        "line_correct": line_ok,
        "category_correct": category_ok,
        "change_type_correct": change_ok,
        "confidence_ok": confidence_ok,
    }


def failed_score() -> dict:
    """The score of an answer that never parsed."""
    return {
        "valid_json": False,
        "function_correct": False,
        "line_number_correct": False,
        "line_correct": False,
        "category_correct": False,
        "change_type_correct": False,
        "confidence_ok": False,
    }
