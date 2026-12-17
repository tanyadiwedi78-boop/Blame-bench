from blamebench.calibration import bucket_rows, direction, expected_calibration_error, summary

ROWS = [
    {"answer": {"confidence": 0.9}, "score": {"function_correct": True, "line_number_correct": True, "category_correct": True}},
    {"answer": {"confidence": 0.9}, "score": {"function_correct": False, "line_number_correct": False, "category_correct": False}},
    {"answer": {"confidence": 0.6}, "score": {"function_correct": True, "line_number_correct": False, "category_correct": True}},
]


def test_buckets_hold_the_right_counts() -> None:
    table = bucket_rows(ROWS, "function_correct", [0.0, 0.7, 1.0001])
    assert table[0]["count"] == 1
    assert table[1]["count"] == 2


def test_the_calibration_error_is_the_weighted_gap() -> None:
    table = bucket_rows(ROWS, "function_correct", [0.0, 0.7, 1.0001])
    # One case at 0.6 that was right (gap 0.4) and two at 0.9 where one was right (gap 0.4).
    assert expected_calibration_error(table, 3) == 0.4


def test_direction_reads_the_sign_of_the_gap() -> None:
    assert direction(0.9, 0.7) == "overconfident"
    assert direction(0.5, 0.8) == "underconfident"
    assert direction(0.71, 0.70) == "roughly calibrated"


def test_summary_reports_the_headline_numbers() -> None:
    result = summary(ROWS, "function")
    assert result["cases"] == 3
    assert result["accuracy"] == 0.6667
    assert result["mean_confidence"] == 0.8
    assert result["direction"] == "overconfident"
