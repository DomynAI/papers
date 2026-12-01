"""LLMClient against a fake OpenAI-compatible endpoint: what it sends and how it falls back."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from verity_builder.llm.client import LLMClient


class _FakeEndpoint(BaseHTTPRequestHandler):
    requests: list[dict] = []
    ignore_n = False

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        n = 1 if type(self).ignore_n else body.get("n", 1)
        choices = [
            {"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": f"reply {i}"}}
            for i in range(n)
        ]
        data = json.dumps(
            {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"], "choices": choices}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def endpoint() -> Iterator[str]:
    _FakeEndpoint.requests = []
    _FakeEndpoint.ignore_n = False
    server = HTTPServer(("127.0.0.1", 0), _FakeEndpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_complete_sends_one_chat_request(endpoint: str) -> None:
    client = LLMClient(base_url=endpoint, api_key="key", model="default-model")
    assert client.complete("hello", model="m", temperature=0.3, max_tokens=99) == "reply 0"
    (request,) = _FakeEndpoint.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer key"
    body = request["body"]
    assert body["model"] == "m"
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 99
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == "hello"


def test_complete_uses_the_client_model_by_default(endpoint: str) -> None:
    LLMClient(base_url=endpoint, api_key="key", model="default-model").complete("hello")
    assert _FakeEndpoint.requests[0]["body"]["model"] == "default-model"


def test_complete_n_batches_into_one_request(endpoint: str) -> None:
    client = LLMClient(base_url=endpoint, api_key="key", model="m")
    assert client.complete_n("hi", n=3) == ["reply 0", "reply 1", "reply 2"]
    assert len(_FakeEndpoint.requests) == 1
    assert _FakeEndpoint.requests[0]["body"]["n"] == 3


def test_complete_n_tops_up_when_the_endpoint_ignores_n(endpoint: str) -> None:
    _FakeEndpoint.ignore_n = True
    client = LLMClient(base_url=endpoint, api_key="key", model="m")
    assert client.complete_n("hi", n=3) == ["reply 0"] * 3
    assert len(_FakeEndpoint.requests) == 3


def test_missing_key_fails_with_a_message() -> None:
    with pytest.raises(ValueError, match="VERITY_LLM_API_KEY"):
        LLMClient(base_url="http://localhost:1/v1", api_key="", model="m")
