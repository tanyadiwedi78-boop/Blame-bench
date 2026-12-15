import os
from pathlib import Path

import pytest

from blamebench.brain import (
    API_KEY_VAR,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    api_key_from_env,
    get_diagnosis,
    parse_answer,
    read_env_file,
)

STUB = Path(__file__).resolve().parent.parent / "samples" / "stub_answer.json"


def test_a_plain_json_object_is_accepted() -> None:
    assert parse_answer('{"cause_category": "flip_comparison"}') == {"cause_category": "flip_comparison"}


def test_a_code_fence_is_stripped() -> None:
    text = '```json\n{"cause_category": "flip_comparison"}\n```'
    assert parse_answer(text) == {"cause_category": "flip_comparison"}


def test_a_list_is_refused() -> None:
    with pytest.raises(ValueError):
        parse_answer("[1, 2, 3]")


def test_text_that_is_not_json_is_refused() -> None:
    with pytest.raises(ValueError):
        parse_answer("the answer is probably the shipping fee")


def test_the_env_file_is_read(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text('# a comment\n\n' + API_KEY_VAR + '="abc123"\nOTHER=value\n', encoding="utf-8")
    values = read_env_file(env)
    assert values[API_KEY_VAR] == "abc123"
    assert values["OTHER"] == "value"


def test_a_missing_env_file_is_empty(tmp_path: Path) -> None:
    assert read_env_file(tmp_path / "missing.env") == {}


def test_the_shell_wins_over_the_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(API_KEY_VAR + "=from-the-file\n", encoding="utf-8")
    saved = os.environ.get(API_KEY_VAR)
    os.environ[API_KEY_VAR] = "from-the-shell"
    try:
        assert api_key_from_env(env) == "from-the-shell"
    finally:
        if saved is None:
            del os.environ[API_KEY_VAR]
        else:
            os.environ[API_KEY_VAR] = saved


def test_the_file_supplies_the_key_when_the_shell_is_silent(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(API_KEY_VAR + "=from-the-file\n", encoding="utf-8")
    saved = os.environ.pop(API_KEY_VAR, None)
    try:
        assert api_key_from_env(env) == "from-the-file"
    finally:
        if saved is not None:
            os.environ[API_KEY_VAR] = saved


def test_the_http_brain_says_which_variable_to_set(tmp_path: Path) -> None:
    saved = os.environ.pop(API_KEY_VAR, None)
    try:
        with pytest.raises(ValueError) as caught:
            get_diagnosis("prompt", "http", None, DEFAULT_BASE_URL, DEFAULT_MODEL, 5, tmp_path / "missing.env")
    finally:
        if saved is not None:
            os.environ[API_KEY_VAR] = saved
    assert API_KEY_VAR in str(caught.value)


def test_the_stub_brain_still_works(tmp_path: Path) -> None:
    answer = get_diagnosis("prompt", "stub", STUB, DEFAULT_BASE_URL, DEFAULT_MODEL, 5, tmp_path / "missing.env")
    assert sorted(answer) == ["cause_category", "change_type", "confidence", "evidence_line", "suspect_function"]


def test_the_default_provider_is_free_and_openai_compatible() -> None:
    assert "generativelanguage.googleapis.com" in DEFAULT_BASE_URL
    assert DEFAULT_BASE_URL.endswith("/openai")
    assert DEFAULT_MODEL.startswith("gemini-")
