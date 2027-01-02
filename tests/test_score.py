from blamebench.score import expected_function, parse_evidence_line, score_answer

CASE = {
    "repo": "tiny",
    "module": "src/shipping.py",
    "function": "shipping_fee",
    "kind": "flip_comparison",
    "change_type": "change_operator",
    "line": 2,
    "line_before": "    if weight_kg <= 5:",
    "line_after": "    if weight_kg < 5:",
}

GOOD_ANSWER = {
    "cause_category": "flip_comparison",
    "suspect_function": "src/shipping.py::shipping_fee",
    "evidence_line": "src/shipping.py:2: if weight_kg <= 5:",
    "change_type": "change_operator",
    "confidence": 0.81,
}


def test_expected_function_is_path_and_name() -> None:
    assert expected_function(CASE) == "src/shipping.py::shipping_fee"


def test_evidence_line_parses() -> None:
    parsed = parse_evidence_line("src/shipping.py:2: if weight_kg < 5:")
    assert parsed == ("src/shipping.py", 2, "if weight_kg < 5:")


def test_evidence_line_rejects_junk() -> None:
    assert parse_evidence_line("no numbers here") is None
    assert parse_evidence_line(None) is None


def test_a_correct_answer_scores_every_field() -> None:
    score = score_answer(GOOD_ANSWER, CASE)
    assert score["function_correct"] is True
    assert score["line_correct"] is True
    assert score["category_correct"] is True
    assert score["change_type_correct"] is True
    assert score["confidence_ok"] is True


def test_quoting_the_line_after_the_edit_does_not_count() -> None:
    answer = dict(GOOD_ANSWER)
    answer["evidence_line"] = "src/shipping.py:2: if weight_kg < 5:"
    score = score_answer(answer, CASE)
    assert score["line_correct"] is False


def test_the_right_line_number_with_invented_text_still_counts_as_the_number() -> None:
    answer = dict(GOOD_ANSWER)
    answer["evidence_line"] = "src/shipping.py:2: if weight_kg < 5:"
    score = score_answer(answer, CASE)
    assert score["line_number_correct"] is True
    assert score["line_correct"] is False


def test_the_right_function_with_the_wrong_line_scores_one_of_two() -> None:
    answer = dict(GOOD_ANSWER)
    answer["evidence_line"] = "src/shipping.py:9: return base"
    score = score_answer(answer, CASE)
    assert score["function_correct"] is True
    assert score["line_correct"] is False


def test_the_wrong_function_scores_nothing_on_attribution() -> None:
    answer = dict(GOOD_ANSWER)
    answer["suspect_function"] = "src/shipping.py::discount_rate"
    score = score_answer(answer, CASE)
    assert score["function_correct"] is False


def test_confidence_outside_the_range_is_flagged() -> None:
    answer = dict(GOOD_ANSWER)
    answer["confidence"] = 4.2
    score = score_answer(answer, CASE)
    assert score["confidence_ok"] is False


def test_missing_keys_do_not_raise() -> None:
    score = score_answer({}, CASE)
    assert score["function_correct"] is False
    assert score["valid_json"] is True
