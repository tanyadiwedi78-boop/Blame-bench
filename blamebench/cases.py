"""Reading, writing and splitting cases so no function sits on both sides."""

from __future__ import annotations

import json
import random
from pathlib import Path

from blamebench.config import CAUSE_CATEGORIES


def write_cases(path: Path, cases: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")
    return len(cases)


def read_cases(path: Path) -> list[dict]:
    if not path.exists():
        return []
    cases = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            cases.append(json.loads(text))
    return cases


def case_key(case: dict) -> tuple[str, str, str]:
    return (case["repo"], case["module"], case["function"])


def split_cases(cases: list[dict], seed: int, train_ratio: float) -> tuple[list[dict], list[dict]]:
    """Split by function, never by case, so the eval functions were never trained on."""
    keys = []
    for case in cases:
        key = case_key(case)
        if key not in keys:
            keys.append(key)
    keys.sort()
    shuffled = list(keys)
    random.Random(seed).shuffle(shuffled)
    train_count = int(len(shuffled) * train_ratio)
    train_keys = set(shuffled[:train_count])
    train = []
    held_out = []
    for case in cases:
        if case_key(case) in train_keys:
            train.append(case)
        else:
            held_out.append(case)
    return train, held_out


def assert_no_overlap(train: list[dict], held_out: list[dict]) -> None:
    train_keys = set()
    for case in train:
        train_keys.add(case_key(case))
    for case in held_out:
        if case_key(case) in train_keys:
            raise ValueError("function on both sides of the split: " + str(case_key(case)))


def kind_counts(cases: list[dict]) -> dict:
    counts = {}
    for kind in CAUSE_CATEGORIES:
        counts[kind] = 0
    for case in cases:
        counts[case["kind"]] = counts.get(case["kind"], 0) + 1
    return counts


def eval_deficits(held_out: list[dict], min_per_kind: int) -> dict:
    counts = kind_counts(held_out)
    deficits = {}
    for kind, count in counts.items():
        if count < min_per_kind:
            deficits[kind] = min_per_kind - count
    return deficits


def split_report(train: list[dict], held_out: list[dict], min_per_kind: int) -> str:
    train_counts = kind_counts(train)
    eval_counts = kind_counts(held_out)
    lines = []
    lines.append("total cases: " + str(len(train) + len(held_out)))
    lines.append("train cases: " + str(len(train)))
    lines.append("eval cases: " + str(len(held_out)))
    lines.append("")
    lines.append("kind".ljust(20) + "train".rjust(7) + "eval".rjust(7))
    for kind in CAUSE_CATEGORIES:
        lines.append(kind.ljust(20) + str(train_counts[kind]).rjust(7) + str(eval_counts[kind]).rjust(7))
    lines.append("")
    deficits = eval_deficits(held_out, min_per_kind)
    if not deficits:
        lines.append("every kind has at least " + str(min_per_kind) + " eval cases")
    else:
        lines.append("still short of " + str(min_per_kind) + " eval cases per kind:")
        for kind, missing in deficits.items():
            lines.append("  " + kind + ": " + str(missing) + " more")
    return "\n".join(lines)
