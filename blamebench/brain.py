"""Two ways to get a diagnosis: a fixed stub, or any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from blamebench.config import HTTP_BACKOFF_S, HTTP_RETRIES, HTTP_THROTTLE_S

# Gemini's OpenAI-compatible endpoint: the default model is free of charge on the free tier.
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# gemini-3.8-flash answered with a 503 and then timed out on 17 Dec 2026, so the default is the lite model that answered.
DEFAULT_MODEL = "gemini-3.1-flash-lite"
API_KEY_VAR = "GEMINI_API_KEY"
DEFAULT_TIMEOUT_S = 90
DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.splitlines()
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def parse_answer(text: str) -> dict:
    cleaned = strip_code_fence(text)
    try:
        answer = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError("the answer was not JSON: " + str(error)) from error
    if not isinstance(answer, dict):
        raise ValueError("the answer was not a JSON object")
    return answer


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines from a .env file, empty when the file is not there."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        name, value = text.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def api_key_from_env(env_path: Path) -> str:
    """The real environment wins, so a shell export can override the file."""
    from_process = os.environ.get(API_KEY_VAR, "")
    if from_process:
        return from_process
    return read_env_file(env_path).get(API_KEY_VAR, "")


def ask_stub(stub_path: Path) -> str:
    return stub_path.read_text(encoding="utf-8")


def openai_body(prompt: str, model: str, max_tokens: int | None = None, stream: bool = False) -> dict:
    """The request body every OpenAI-compatible endpoint here takes: one user message, greedy decoding."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if stream:
        body["stream"] = True
    return body


def ask_http(
    prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int,
    max_tokens: int | None = None,
) -> str:
    body = openai_body(prompt, model, max_tokens)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError("the brain call failed: " + str(error)) from error
    choices = payload.get("choices")
    if not choices:
        raise RuntimeError("the brain returned no choices")
    return choices[0]["message"]["content"]


def stream_pieces(payload: dict) -> tuple[str, str]:
    """The text and the finish reason carried by one streaming chunk, either of which may be empty."""
    text = ""
    finish_reason = ""
    for choice in payload.get("choices", []):
        text = text + (choice.get("delta", {}).get("content") or "")
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
    return text, finish_reason


def ask_local_stream(
    prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int,
    max_tokens: int,
) -> dict:
    """One streamed reply from a local server, with the first-token time and the speed it arrived at."""
    body = openai_body(prompt, model, max_tokens, stream=True)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        method="POST",
    )
    started = time.time()
    pieces = []
    first_token_s = 0.0
    finish_reason = ""
    timings = {}
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_text = line[len("data:"):].strip()
                if chunk_text == "[DONE]":
                    break
                try:
                    payload = json.loads(chunk_text)
                except json.JSONDecodeError:
                    continue
                if payload.get("timings"):
                    timings = payload["timings"]
                text, reason = stream_pieces(payload)
                if text and not first_token_s:
                    first_token_s = time.time() - started
                if text:
                    pieces.append(text)
                if reason:
                    finish_reason = reason
    except urllib.error.URLError as error:
        raise RuntimeError("the local brain call failed: " + str(error)) from error
    wall_s = time.time() - started
    reply = "".join(pieces)
    if not reply:
        raise RuntimeError("the local brain returned no text")
    # The server reports its own speed, so its number wins and the wall clock is only the fallback.
    tokens = int(timings.get("predicted_n", 0))
    if not tokens:
        tokens = len(pieces)
    speed = float(timings.get("predicted_per_second", 0.0))
    if not speed and wall_s > 0:
        speed = round(tokens / wall_s, 2)
    return {
        "text": reply,
        "first_token_s": first_token_s or wall_s,
        "wall_s": round(wall_s, 3),
        "tokens": tokens,
        "tokens_per_second": speed,
        "finish_reason": finish_reason,
        "prompt_tokens": int(timings.get("prompt_n", 0)),
    }


RETRY_STATUS = {429, 500, 502, 503, 504}
STATUS_PATTERN = re.compile(r"HTTP Error (\d{3})")


def status_from_error(message: str) -> int | None:
    """The HTTP status inside a RuntimeError message, or None when there was no status."""
    match = STATUS_PATTERN.search(message)
    if match is None:
        return None
    return int(match.group(1))


def retry_delay(attempt: int, backoff_s: float) -> float:
    """Exponential backoff, so a burst of 429s does not hammer the key."""
    return round(backoff_s * (2 ** attempt), 1)


def ask_http_retrying(
    prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int,
    retries: int = HTTP_RETRIES,
    backoff_s: float = HTTP_BACKOFF_S,
    throttle_s: float = HTTP_THROTTLE_S,
    sleep=time.sleep,
    log=print,
) -> str:
    """Ask once, and retry a rate limit or a server error with backoff, a bounded number of times."""
    last_error = ""
    for attempt in range(retries + 1):
        if throttle_s > 0:
            sleep(throttle_s)
        try:
            return ask_http(prompt, base_url, model, api_key, timeout_s)
        except RuntimeError as error:
            last_error = str(error)
            status = status_from_error(last_error)
            # A bad key or a bad model id will never succeed, so stop at once.
            if status is not None and status not in RETRY_STATUS:
                raise
            if attempt == retries:
                break
            delay = retry_delay(attempt, backoff_s)
            log("call failed (" + last_error[:70] + "), retrying in " + str(delay) + "s")
            sleep(delay)
    raise RuntimeError("gave up after " + str(retries + 1) + " attempts: " + last_error)


def get_diagnosis(
    prompt: str,
    mode: str,
    stub_path: Path | None,
    base_url: str,
    model: str,
    timeout_s: int,
    env_path: Path = DEFAULT_ENV_PATH,
    retries: int = HTTP_RETRIES,
    backoff_s: float = HTTP_BACKOFF_S,
    throttle_s: float = HTTP_THROTTLE_S,
) -> dict:
    """One function, two adapters, the same dict out."""
    if mode == "stub":
        if stub_path is None:
            raise ValueError("the stub brain needs a stub_path")
        return parse_answer(ask_stub(stub_path))
    if mode == "http":
        api_key = api_key_from_env(env_path)
        if not api_key:
            raise ValueError("set " + API_KEY_VAR + " in the environment or in .env before using the http brain")
        if not model:
            raise ValueError("pass a model id before using the http brain")
        return parse_answer(
            ask_http_retrying(prompt, base_url, model, api_key, timeout_s, retries, backoff_s, throttle_s)
        )
    raise ValueError("unknown brain mode: " + mode)
