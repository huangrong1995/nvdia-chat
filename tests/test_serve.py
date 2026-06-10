"""Tests for serve.py: OpenAI-compatible HTTP proxy."""
import pytest
import threading
from http.client import HTTPConnection
from http.server import HTTPServer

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
