"""Run one brain over the eval split and write the numbers to results.md."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

from blamebench.config import CAUSE_CATEGORIES, INCOMPLETE_VALID_JSON
from blamebench.prompt import build_prompt
from blamebench.score import failed_score, score_answer


def wilson_interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% interval for a rate, so a small move is not read as a finding."""
    if total <= 0:
        return (0.0, 0.0)
    rate = hits / total
    spread = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / spread
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / spread
    return (round(centre - half, 4), round(centre + half, 4))


def interval_text(hits: int, total: int) -> str:
    low, high = wilson_interval(hits, total)
    return "[" + str(low) + ", " + str(high) + "]"


def prompt_for_case(case: dict) -> str:
    return build_prompt(case["failing_test"], case["short_summary"], case["traceback"], case["candidates"])


def run_brain_over_cases(cases: list[dict], brain_fn) -> list[dict]:
    rows = []
    for case in cases:
        row = {"case": case, "answer": {}}
        try:
            answer = brain_fn(prompt_for_case(case))
        except (ValueError, RuntimeError) as error:
            row["error"] = str(error)
            row["score"] = failed_score()
            rows.append(row)
            continue
        row["answer"] = answer
        row["score"] = score_answer(answer, case)
        rows.append(row)
    return rows


def accuracy(rows: list[dict], field: str) -> float:
    if not rows:
        return 0.0
    hits = 0
    for row in rows:
        if row["score"].get(field):
            hits = hits + 1
    return round(hits / len(rows), 4)


def answered_rows(rows: list[dict]) -> list[dict]:
    """Only the cases the model actually answered; a failed call is not a wrong answer."""
    return [row for row in rows if not row.get("error")]


def summarize(rows: list[dict]) -> dict:
    answered = answered_rows(rows)
    return {
        "cases": len(rows),
        "answered": len(answered),
        "failed": len(rows) - len(answered),
        "top1_function": accuracy(answered, "function_correct"),
        "line_number": accuracy(answered, "line_number_correct"),
        "evidence_line": accuracy(answered, "line_correct"),
        "category": accuracy(answered, "category_correct"),
        "change_type": accuracy(answered, "change_type_correct"),
        "valid_json": accuracy(answered, "valid_json"),
    }


def confusion_table(rows: list[dict]) -> list[dict]:
    table = []
    for true_kind in CAUSE_CATEGORIES:
        counts = {}
        for predicted in CAUSE_CATEGORIES:
            counts[predicted] = 0
        table.append({"true": true_kind, "counts": counts})
    for row in rows:
        true_kind = row["case"]["kind"]
        predicted = row["answer"].get("cause_category")
        for entry in table:
            if entry["true"] != true_kind:
                continue
            if predicted in entry["counts"]:
                entry["counts"][predicted] = entry["counts"][predicted] + 1
    return table


def kind_counts(cases: list[dict]) -> dict:
    counts = {}
    for kind in CAUSE_CATEGORIES:
        counts[kind] = 0
    for case in cases:
        counts[case["kind"]] = counts.get(case["kind"], 0) + 1
    return counts


def trivial_baselines(cases: list[dict]) -> dict:
    """What you score by always answering the most common function, or the most common kind."""
    if not cases:
        return {"most_common_function": 0.0, "most_common_category": 0.0}
    function_counts = {}
    for case in cases:
        key = case["module"] + "::" + case["function"]
        function_counts[key] = function_counts.get(key, 0) + 1
    kind_counts_here = kind_counts(cases)
    best_function = max(function_counts.values())
    best_kind = max(kind_counts_here.values())
    return {
        "most_common_function": round(best_function / len(cases), 4),
        "most_common_category": round(best_kind / len(cases), 4),
    }


def pick_specimens(rows: list[dict], limit: int) -> list[dict]:
    """The lowest-confidence wrong case for each kind, until the limit is reached."""
    by_kind = {}
    for row in rows:
        if row["score"]["category_correct"] and row["score"]["function_correct"]:
            continue
        confidence = row["answer"].get("confidence")
        if not isinstance(confidence, (int, float)):
            confidence = 0.0
        current = by_kind.get(row["case"]["kind"])
        if current is None or float(confidence) < current["confidence"]:
            by_kind[row["case"]["kind"]] = {"confidence": float(confidence), "row": row}
    picked = []
    for kind in CAUSE_CATEGORIES:
        if len(picked) >= limit:
            break
        if kind in by_kind:
            picked.append(by_kind[kind]["row"])
    return picked


def results_markdown(summary: dict, table: list[dict], baselines: dict, specimens: list[dict], label: str, model_id: str) -> str:
    lines = []
    lines.append("# results: " + label)
    lines.append("")
    lines.append("model: " + model_id)
    lines.append("")
    lines.append("date: " + date.today().isoformat())
    lines.append("")
    total = summary["answered"]
    lines.append("cases: " + str(summary["cases"]) + ", answered: " + str(summary["answered"]) + ", failed calls: " + str(summary["failed"]))
    lines.append("")
    if summary["failed"]:
        lines.append(
            "**Incomplete run: " + str(summary["failed"]) + " of " + str(summary["cases"]) + " calls failed and are "
            "excluded from every number below. Accuracy is over the " + str(summary["answered"]) + " cases that answered.**"
        )
        lines.append("")
    if summary["valid_json"] < INCOMPLETE_VALID_JSON:
        lines.append(
            "**Valid JSON is " + str(summary["valid_json"]) + ", below " + str(INCOMPLETE_VALID_JSON) + ". The model did "
            "not answer in the required format often enough for these numbers to mean anything; check the rate limit "
            "and the model id before reading them.**"
        )
        lines.append("")
    lines.append("| metric | value | 95% interval |")
    lines.append("| --- | --- | --- |")
    lines.append("| top-1 function accuracy | " + str(summary["top1_function"]) + " | " + interval_text(round(summary["top1_function"] * total), total) + " |")
    lines.append("| line number accuracy (headline) | " + str(summary["line_number"]) + " | " + interval_text(round(summary["line_number"] * total), total) + " |")
    lines.append("| evidence line accuracy, quoted text exactly | " + str(summary["evidence_line"]) + " | " + interval_text(round(summary["evidence_line"] * total), total) + " |")
    lines.append("| category accuracy | " + str(summary["category"]) + " | " + interval_text(round(summary["category"] * total), total) + " |")
    lines.append("| change type accuracy | " + str(summary["change_type"]) + " | " + interval_text(round(summary["change_type"] * total), total) + " |")
    lines.append("| valid JSON | " + str(summary["valid_json"]) + " | " + interval_text(round(summary["valid_json"] * total), total) + " |")
    lines.append("")
    lines.append("Read a difference between two runs as real only when the intervals do not overlap and a paired test on the same cases agrees.")
    lines.append("")
    lines.append("## trivial baselines on this eval split")
    lines.append("")
    lines.append("| baseline | value |")
    lines.append("| --- | --- |")
    lines.append("| always the most common function | " + str(baselines["most_common_function"]) + " |")
    lines.append("| always the most common category | " + str(baselines["most_common_category"]) + " |")
    lines.append("")
    lines.append("## confusion, true kind against predicted kind")
    lines.append("")
    header = "| true |"
    divider = "| --- |"
    for kind in CAUSE_CATEGORIES:
        header = header + " " + kind + " |"
        divider = divider + " --- |"
    lines.append(header)
    lines.append(divider)
    for entry in table:
        row_text = "| " + entry["true"] + " |"
        for kind in CAUSE_CATEGORIES:
            row_text = row_text + " " + str(entry["counts"][kind]) + " |"
        lines.append(row_text)
    lines.append("")
    lines.append("## wrong answers to read")
    lines.append("")
    if not specimens:
        lines.append("No wrong answers on this run.")
    for row in specimens:
        case = row["case"]
        lines.append("### " + case["kind"] + " in " + case["module"] + "::" + case["function"])
        lines.append("")
        lines.append("truth: line " + str(case["line"]) + ", change " + case["change_type"])
        lines.append("")
        lines.append("answer: " + str(row["answer"]))
        lines.append("")
        lines.append("test output:")
        lines.append("")
        lines.append("```")
        lines.append(case["short_summary"])
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def write_results(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
