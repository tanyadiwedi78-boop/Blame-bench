import json
from pathlib import Path

from blamebench.config import CAUSE_CATEGORIES, CAUSE_TO_CHANGE
from blamebench.prompt import build_prompt
from blamebench.train import build_label, build_pair, build_pairs, label_problem, write_pairs

CONTRACT = Path(__file__).resolve().parent.parent / "contract" / "v1.json"

CASE = {
    "repo": "tiny_repo",
    "module": "shipping.py",
    "function": "shipping_fee",
    "kind": "flip_comparison",
    "change_type": "change_operator",
    "line": 2,
    "line_before": "    if weight_kg <= 5:",
    "line_after": "    if weight_kg < 5:",
    "failing_test": "test_shipping.py::test_fee_at_exactly_five_kilos",
    "short_summary": "E   assert 48 == 40",
    "traceback": "FAILED test_shipping.py::test_fee_at_exactly_five_kilos",
    "candidates": [{"path": "shipping.py", "name": "shipping_fee", "lineno": 1, "end_lineno": 8, "source": "def shipping_fee(weight_kg):\n    if weight_kg <= 5:\n        return 40\n    return 48"}],
}


def broken(**changes) -> dict:
    case = dict(CASE)
    for key in changes:
        case[key] = changes[key]
    return case


def test_a_good_case_can_be_labelled() -> None:
    assert label_problem(CASE) == ""


def test_the_label_has_exactly_the_five_contract_keys() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    label = build_label(CASE)
    assert sorted(label) == sorted(contract["required_keys"])
    assert label["cause_category"] in contract["cause_category"]
    assert label["change_type"] in contract["change_type"]


def test_the_label_names_the_line_the_model_is_shown() -> None:
    label = build_label(CASE)
    assert label["suspect_function"] == "shipping.py::shipping_fee"
    assert label["evidence_line"] == "shipping.py:2: if weight_kg <= 5:"
    assert label["confidence"] == 1.0


def test_the_target_line_exists_in_the_prompt_the_model_reads() -> None:
    pair = build_pair(CASE)
    target = pair["answer"]["evidence_line"].split(": ", 1)[1]
    source = CASE["candidates"][0]["source"]
    assert target in pair["prompt"]
    assert target in source


def test_the_prompt_is_the_one_the_evaluator_sends() -> None:
    pair = build_pair(CASE)
    expected = build_prompt(CASE["failing_test"], CASE["short_summary"], CASE["traceback"], CASE["candidates"])
    assert pair["prompt"] == expected
    assert CASE["failing_test"] in pair["prompt"]


def test_every_kind_maps_to_its_own_change_type() -> None:
    for kind in CAUSE_CATEGORIES:
        case = broken(kind=kind, change_type=CAUSE_TO_CHANGE[kind])
        assert label_problem(case) == ""


def test_an_unknown_kind_is_refused() -> None:
    assert label_problem(broken(kind="bad_luck")) == "kind is not one of the six"


def test_a_change_type_that_does_not_match_the_kind_is_refused() -> None:
    assert label_problem(broken(change_type="change_constant")) == "change_type does not match the kind"


def test_a_line_that_did_not_change_is_refused() -> None:
    assert label_problem(broken(line_after="    if weight_kg <= 5:")) == "the visible line did not change"


def test_a_case_with_no_candidates_is_refused() -> None:
    assert label_problem(broken(candidates=[])) == "no candidate functions"


def test_a_case_with_no_line_number_is_refused() -> None:
    assert label_problem(broken(line=0)) == "no line number"


def test_a_case_with_no_test_or_traceback_is_refused() -> None:
    assert label_problem(broken(traceback="")) == "no failing test or traceback"


def test_refused_cases_are_counted_not_dropped(tmp_path: Path) -> None:
    cases = [CASE, broken(kind="bad_luck"), broken(candidates=[]), broken(line=0)]
    result = build_pairs(cases)
    assert len(result["pairs"]) == 1
    assert len(result["refused"]) == 3
    assert result["refused_reasons"]["kind is not one of the six"] == 1
    assert result["refused_reasons"]["no candidate functions"] == 1
    assert result["refused_reasons"]["no line number"] == 1
    assert result["refused"][0]["case"] == "tiny_repo::shipping.py::shipping_fee"


def test_the_written_file_is_one_json_object_per_line(tmp_path: Path) -> None:
    result = build_pairs([CASE, CASE])
    out = tmp_path / "pairs.jsonl"
    written = write_pairs(out, result["pairs"])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert written == 2
    assert len(lines) == 2
    for line in lines:
        row = json.loads(line)
        assert sorted(row) == ["answer", "prompt"]
        assert sorted(row["answer"]) == ["cause_category", "change_type", "confidence", "evidence_line", "suspect_function"]
