"""Tests for serve.py: OpenAI-compatible HTTP proxy."""
import json
import time

import pytest
import threading
from http.client import HTTPConnection

from serve import ServeServer
from api import NVIDIAAPI


@pytest.fixture
def server(monkeypatch):
    """Spin up a real ServeServer on 127.0.0.1:0, yield (server, port)."""
    # Default: no NVIDIA calls; tests that need them will override
    monkeypatch.setattr(NVIDIAAPI, "get_models", lambda self, **kw: {"object": "list", "data": []})
    monkeypatch.setattr(NVIDIAAPI, "chat", lambda self, **kw: {
        "response": {"choices": [{"message": {"content": "ok", "role": "assistant"}}]},
        "http_code": 200, "elapsed": 0.1, "time_total": 0.1, "time_ttfb": 0.1,
    })
    monkeypatch.setattr(NVIDIAAPI, "_chat_stream", lambda self, payload, timeout, **kw: iter([]))

    srv = ServeServer(host="127.0.0.1", port=0, api_key="")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def _get(port, path):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    conn.request("GET", path)
    return conn.getresponse()


def _post(port, path, body, content_length=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    headers = {"Content-Type": "application/json"}
    if content_length is not None:
        headers["Content-Length"] = str(content_length)
    conn.request("POST", path, body=body, headers=headers)
    return conn.getresponse()


class TestRouting:
    def test_unknown_path_returns_404(self, server):
        srv, port = server
        resp = _get(port, "/nope")
        assert resp.status == 404
        body = resp.read()
        assert b"not found" in body
        assert b"nope" in body

    def test_unknown_method_on_known_path_returns_405(self, server):
        srv, port = server
        # /v1/models only supports GET; POST should be 405
        resp = _post(port, "/v1/models", b"{}")
        assert resp.status == 405
        assert resp.getheader("Allow") == "GET"


class TestHealth:
    def test_health_returns_ok_with_uptime(self, server):
        srv, port = server
        time.sleep(0.1)  # let uptime tick
        resp = _get(port, "/health")
        assert resp.status == 200
        body = json.loads(resp.read())
        assert body["status"] == "ok"
        assert body["uptime"] > 0.0

    def test_health_increments_request_count(self, server):
        srv, port = server
        for _ in range(3):
            _get(port, "/health").read()
        # request_count is bumped on the server, not per-handler;
        # check via the server attribute
        assert srv.request_count == 3


class TestAuth:
    def test_localhost_no_auth_required(self, server):
        # server fixture uses 127.0.0.1, no api_key → no auth needed
        srv, port = server
        resp = _get(port, "/health")
        assert resp.status == 200

    def test_external_no_api_key_refuses_all_traffic(self, monkeypatch):
        # Server bound to 0.0.0.0 with no api_key → localhost_only = False
        # → all external traffic returns 401
        monkeypatch.setattr(NVIDIAAPI, "get_models", lambda self, **kw: {"object": "list", "data": []})
        srv = ServeServer(host="0.0.0.0", port=0, api_key="")
        # Manually flip localhost_only to False (simulating non-loopback bind)
        srv.localhost_only = False
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            resp = _get(port, "/health")  # /health is unauth'd; use a gated path
            # /health is intentionally not gated; use a path that IS gated
            resp = _get(port, "/v1/models")
            assert resp.status == 401
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_external_correct_api_key_allowed(self, monkeypatch):
        monkeypatch.setattr(NVIDIAAPI, "get_models", lambda self, **kw: {"object": "list", "data": []})
        srv = ServeServer(host="0.0.0.0", port=0, api_key="secret123")
        srv.localhost_only = False
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            conn = HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/v1/models", headers={"Authorization": "Bearer secret123"})
            resp = conn.getresponse()
            assert resp.status == 200
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_external_wrong_api_key_rejected(self, monkeypatch):
        monkeypatch.setattr(NVIDIAAPI, "get_models", lambda self, **kw: {"object": "list", "data": []})
        srv = ServeServer(host="0.0.0.0", port=0, api_key="secret123")
        srv.localhost_only = False
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            conn = HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
            resp = conn.getresponse()
            assert resp.status == 401
            assert resp.getheader("WWW-Authenticate") == "Bearer"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


class TestChatNonStream:
    def test_chat_non_stream_forwards_body_and_returns_response(self, monkeypatch):
        captured = {}

        def fake_chat(self, *, model, messages, max_tokens=1024, temperature=0.7,
                      stream=False, timeout=120, thinking=True, tools=None):
            captured["payload_args"] = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
            return {
                "response": {"id": "x", "choices": [{"message": {"role": "assistant", "content": "hello back"}}]},
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)

        srv = ServeServer(host="127.0.0.1", port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            body = json.dumps({
                "model": "qwen/qwen3-next-80b-a3b-instruct",
                "messages": [{"role": "user", "content": "hi"}],
            }).encode()
            resp = _post(port, "/v1/chat/completions", body)
            assert resp.status == 200
            assert resp.getheader("Content-Type") == "application/json"
            data = json.loads(resp.read())
            assert data["choices"][0]["message"]["content"] == "hello back"
            assert captured["payload_args"]["model"] == "qwen/qwen3-next-80b-a3b-instruct"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


class TestChatStream:
    def test_chat_stream_forwards_sse_chunks_byte_for_byte(self, monkeypatch):
        chunks = [
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
            b'data: [DONE]\n\n',
        ]

        def fake_stream(self, payload, timeout, **kw):
            return iter(chunks)

        monkeypatch.setattr(NVIDIAAPI, "_chat_stream", fake_stream)

        srv = ServeServer(host="127.0.0.1", port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            body = json.dumps({
                "model": "qwen/qwen3-next-80b-a3b-instruct",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }).encode()
            resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
            assert resp.status == 200
            assert resp.getheader("Content-Type") == "text/event-stream"
            # Read the full body
            data = b""
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                data += chunk
            # All 3 SSE chunks present, in order
            for c in chunks:
                assert c in data, f"missing chunk: {c!r}"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


class TestModelsProxy:
    def test_models_returns_nvidia_response_verbatim(self, monkeypatch):
        sample = {
            "object": "list",
            "data": [
                {"id": "qwen/qwen3-next-80b-a3b-instruct", "object": "model"},
                {"id": "meta/llama-3.1-8b-instruct", "object": "model"},
            ],
        }
        captured = {}

        def fake_get_models(self, **kw):
            captured["called"] = True
            return sample

        monkeypatch.setattr(NVIDIAAPI, "get_models", fake_get_models)

        srv = ServeServer(host="127.0.0.1", port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            resp = _get(port, "/v1/models")
            assert resp.status == 200
            assert resp.getheader("Content-Type") == "application/json"
            body = json.loads(resp.read())
            assert body == sample
            assert captured.get("called") is True
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)
