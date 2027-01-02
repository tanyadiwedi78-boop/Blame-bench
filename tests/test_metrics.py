from blamebench.evaluate import interval_text, wilson_interval


def test_the_interval_brackets_the_rate() -> None:
    low, high = wilson_interval(120, 162)
    assert low < 120 / 162 < high


def test_a_small_sample_gets_a_wide_interval() -> None:
    low, high = wilson_interval(4, 5)
    assert high - low > 0.4


def test_a_full_sample_has_no_spread() -> None:
    assert wilson_interval(162, 162) == (0.9768, 1.0)


def test_interval_text_is_readable() -> None:
    assert interval_text(120, 162) == "[0.6682, 0.8021]"
