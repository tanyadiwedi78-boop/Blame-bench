import pytest

from blamebench import brain as brain_module
from blamebench.evaluate import results_markdown, run_brain_over_cases, summarize


def fake_ask(sequence, calls):
    def inner(prompt, base_url, model, api_key, timeout_s):
        calls.append(prompt)
        item = sequence[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item
    return inner


def test_a_rate_limit_is_retried_and_then_succeeds(monkeypatch) -> None:
    calls = []
    sequence = [
        RuntimeError("the brain call failed: HTTP Error 429: Too Many Requests"),
        RuntimeError("the brain call failed: HTTP Error 503: Service Unavailable"),
        '{"ok": true}',
    ]
    monkeypatch.setattr(brain_module, "ask_http", fake_ask(sequence, calls))
    slept = []
    text = brain_module.ask_http_retrying("p", "u", "m", "k", 10, retries=3, backoff_s=1.0, throttle_s=0, sleep=slept.append)
    assert text == '{"ok": true}'
    assert len(calls) == 3
    assert slept == [1.0, 2.0]


def test_a_bad_key_is_not_retried(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(brain_module, "ask_http", fake_ask([RuntimeError("the brain call failed: HTTP Error 401: Unauthorized")], calls))
    with pytest.raises(RuntimeError):
        brain_module.ask_http_retrying("p", "u", "m", "k", 10, retries=4, backoff_s=1.0, throttle_s=0, sleep=lambda seconds: None)
    assert len(calls) == 1


def test_it_gives_up_after_the_bounded_number_of_attempts(monkeypatch) -> None:
    calls = []
    sequence = [RuntimeError("the brain call failed: HTTP Error 429: Too Many Requests")] * 10
    monkeypatch.setattr(brain_module, "ask_http", fake_ask(sequence, calls))
    with pytest.raises(RuntimeError) as caught:
        brain_module.ask_http_retrying("p", "u", "m", "k", 10, retries=2, backoff_s=1.0, throttle_s=0, sleep=lambda seconds: None)
    assert "gave up after 3 attempts" in str(caught.value)
    assert len(calls) == 3


CASE = {"module": "a.py", "function": "f", "kind": "wrong_variable", "change_type": "swap_names", "line": 3,
        "line_before": "    x = 1", "line_after": "    x = 2", "failing_test": "test_a.py::test_f",
        "short_summary": "E   assert 1 == 2", "traceback": "a.py:3: in f",
        "candidates": [{"path": "a.py", "name": "f", "lineno": 1, "end_lineno": 5, "source": "def f():\n    x = 1"}]}


def test_a_failed_call_is_not_counted_as_a_wrong_answer() -> None:
    def brain_fn(prompt: str) -> dict:
        if "a.py" in prompt:
            raise RuntimeError("the brain call failed: HTTP Error 429: Too Many Requests")
        return {"suspect_function": "a.py::f", "evidence_line": "a.py:3: x = 1", "cause_category": "wrong_variable",
                "change_type": "swap_names", "confidence": 0.9}

    rows = run_brain_over_cases([dict(CASE), dict(CASE)], brain_fn)
    summary = summarize(rows)
    assert summary["cases"] == 2
    assert summary["failed"] == 2
    assert summary["answered"] == 0


def test_the_results_page_says_when_a_run_is_incomplete() -> None:
    rows = [
        {"case": dict(CASE), "answer": {}, "score": {"valid_json": False, "function_correct": False, "line_number_correct": False,
         "line_correct": False, "category_correct": False, "change_type_correct": False, "confidence_ok": False},
         "error": "HTTP Error 429"},
        {"case": dict(CASE), "answer": {"confidence": 0.9}, "score": {"valid_json": True, "function_correct": True,
         "line_number_correct": True, "line_correct": True, "category_correct": True, "change_type_correct": True,
         "confidence_ok": True}},
    ]
    summary = summarize(rows)
    text = results_markdown(summary, [], {"most_common_function": 0.0, "most_common_category": 0.0}, [], "label", "model")
    assert "Incomplete run" in text
    assert "answered: 1" in text
    assert summary["top1_function"] == 1.0
