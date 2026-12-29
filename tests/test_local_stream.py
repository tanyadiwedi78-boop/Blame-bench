"""The local server client: one streamed reply, timed, against a stand-in for llama.cpp."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from blamebench.brain import ask_local_stream, openai_body


class StreamHandler(BaseHTTPRequestHandler):
    """Answers one chat request with three pieces, a finish reason and the server's own timings."""

    pieces = ['{"a": ', "1", "}"]

    def log_message(self, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in self.pieces:
            chunk = {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
        final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "timings": {"prompt_n": 12, "predicted_n": 3, "predicted_per_second": 25.0}}
        self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")


class SilentHandler(StreamHandler):
    """A server that closes the stream without a single piece of text."""

    pieces = []


def start_server(handler: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    """The handler on a free port, plus the OpenAI-compatible base URL it answers on."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = "http://127.0.0.1:" + str(server.server_address[1]) + "/v1"
    return server, base_url


def test_the_body_carries_the_cap_and_the_stream_flag() -> None:
    body = openai_body("prompt", "local", 320, stream=True)
    assert body["max_tokens"] == 320
    assert body["stream"] is True
    assert body["temperature"] == 0
    assert body["messages"][0]["content"] == "prompt"


def test_a_body_without_a_cap_has_no_max_tokens_key() -> None:
    assert "max_tokens" not in openai_body("prompt", "local")


def test_one_streamed_reply_carries_its_text_and_its_speed() -> None:
    server, base_url = start_server(StreamHandler)
    try:
        reply = ask_local_stream("prompt", base_url, "local", "not-needed", 30, 8)
    finally:
        server.shutdown()
    assert reply["text"] == '{"a": 1}'
    assert reply["finish_reason"] == "stop"
    assert reply["tokens"] == 3
    assert reply["tokens_per_second"] == 25.0
    assert reply["prompt_tokens"] == 12
    assert reply["first_token_s"] >= 0.0


def test_a_reply_with_no_text_is_an_error() -> None:
    server, base_url = start_server(SilentHandler)
    try:
        try:
            ask_local_stream("prompt", base_url, "local", "not-needed", 30, 8)
        except RuntimeError as error:
            assert "no text" in str(error)
        else:
            raise AssertionError("a reply with no text should raise")
    finally:
        server.shutdown()
