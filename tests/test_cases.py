import pytest

from blamebench.cases import (
    assert_no_overlap,
    eval_deficits,
    kind_counts,
    split_cases,
    split_report,
)
from blamebench.config import CAUSE_CATEGORIES


def make_cases(function_count: int, kinds: int) -> list[dict]:
    cases = []
    for index in range(function_count):
        for kind_index in range(kinds):
            kind = CAUSE_CATEGORIES[kind_index % len(CAUSE_CATEGORIES)]
            cases.append(
                {
                    "repo": "tiny",
                    "module": "shipping.py",
                    "function": "function_" + str(index),
                    "kind": kind,
                }
            )
    return cases


def test_split_never_puts_a_function_on_both_sides() -> None:
    cases = make_cases(20, 3)
    train, held_out = split_cases(cases, 42, 0.8)
    assert_no_overlap(train, held_out)
    assert len(train) + len(held_out) == len(cases)


def test_split_is_the_same_every_run() -> None:
    cases = make_cases(20, 3)
    first_train, first_eval = split_cases(cases, 42, 0.8)
    second_train, second_eval = split_cases(cases, 42, 0.8)
    assert [case["function"] for case in first_train] == [case["function"] for case in second_train]
    assert [case["function"] for case in first_eval] == [case["function"] for case in second_eval]


def test_a_different_seed_moves_the_boundary() -> None:
    cases = make_cases(20, 3)
    first_train, first_eval = split_cases(cases, 42, 0.8)
    second_train, second_eval = split_cases(cases, 7, 0.8)
    assert [case["function"] for case in first_eval] != [case["function"] for case in second_eval]


def test_overlap_is_refused() -> None:
    cases = make_cases(4, 1)
    with pytest.raises(ValueError):
        assert_no_overlap(cases, cases)


def test_kind_counts_covers_every_kind() -> None:
    counts = kind_counts(make_cases(2, 6))
    assert len(counts) == 6
    for kind in CAUSE_CATEGORIES:
        assert counts[kind] == 2


def test_deficits_report_the_short_kinds() -> None:
    held_out = make_cases(2, 2)
    deficits = eval_deficits(held_out, 30)
    assert deficits[CAUSE_CATEGORIES[0]] == 28
    assert deficits[CAUSE_CATEGORIES[2]] == 30


def test_report_names_every_kind() -> None:
    cases = make_cases(10, 6)
    train, held_out = split_cases(cases, 42, 0.8)
    report = split_report(train, held_out, 30)
    for kind in CAUSE_CATEGORIES:
        assert kind in report
    assert "eval cases" in report
