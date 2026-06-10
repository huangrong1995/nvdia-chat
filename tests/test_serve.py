"""Tests for serve.py: OpenAI-compatible HTTP proxy."""
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest
import threading
from http.client import HTTPConnection
from pathlib import Path

from serve import (
    ServeServer,
    PID_FILE, LOG_FILE,
    read_pid_file, write_pid_file, remove_pid_file,
    is_process_alive, send_signal_and_wait,
    cmd_serve_stop, cmd_serve_status,
)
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


class TestBodyLimits:
    def test_oversized_body_returns_413(self, server):
        srv, port = server
        # 11 MB > 10 MB cap. Use raw socket so the client doesn't try to
        # send the actual body after the server closes the connection.
        s = socket.create_connection(("127.0.0.1", port), timeout=2)
        cl = 11 * 1024 * 1024
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {cl}\r\n"
            f"\r\n"
        ).encode()
        s.sendall(req)
        # Drain until the server closes the connection.
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        s.close()
        assert b"413" in data
        assert b"too large" in data

    def test_post_without_content_length_returns_411(self, server):
        srv, port = server
        # Use raw socket to omit Content-Length
        s = socket.create_connection(("127.0.0.1", port), timeout=2)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\r\n{}")
        # Read status line
        data = s.recv(4096)
        s.close()
        assert b"411" in data

    def test_invalid_json_returns_400(self, server):
        srv, port = server
        body = b"not json at all"
        resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
        assert resp.status == 400
        assert b"invalid JSON" in resp.read()

    def test_missing_model_returns_400(self, server):
        srv, port = server
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
        assert resp.status == 400
        assert b"model" in resp.read()

    def test_missing_messages_returns_400(self, server):
        srv, port = server
        body = json.dumps({"model": "x"}).encode()
        resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
        assert resp.status == 400
        assert b"messages" in resp.read()


class TestErrorResponses:
    def test_nvidia_4xx_forwarded_verbatim(self, monkeypatch):
        def fake_chat(self, **kw):
            return {
                "response": {"error": {"message": "model not found", "type": "invalid_request"}},
                "http_code": 404, "elapsed": 0.1, "time_total": 0.1, "time_ttfb": 0.1,
            }
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)

        srv = ServeServer(host="127.0.0.1", port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "hi"}]}).encode()
            resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
            assert resp.status == 404
            data = json.loads(resp.read())
            assert data["error"]["message"] == "model not found"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_nvidia_unreachable_returns_502(self, monkeypatch):
        def fake_chat(self, **kw):
            raise ConnectionError("could not connect")
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)

        srv = ServeServer(host="127.0.0.1", port=0)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "hi"}]}).encode()
            resp = _post(port, "/v1/chat/completions", body, content_length=len(body))
            assert resp.status == 502
            assert b"unreachable" in resp.read()
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


class TestPIDFile:
    def test_read_missing_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr("serve.PID_FILE", tmp_path / "nope.pid")
        assert read_pid_file() is None

    def test_write_then_read(self, tmp_path, monkeypatch):
        monkeypatch.setattr("serve.PID_FILE", tmp_path / "test.pid")
        write_pid_file(12345)
        assert read_pid_file() == 12345

    def test_remove(self, tmp_path, monkeypatch):
        monkeypatch.setattr("serve.PID_FILE", tmp_path / "test.pid")
        write_pid_file(12345)
        assert read_pid_file() == 12345
        remove_pid_file()
        assert read_pid_file() is None

    def test_is_process_alive_returns_true_for_self(self):
        # Our own process is definitely alive
        assert is_process_alive(os.getpid()) is True

    def test_is_process_alive_returns_false_for_dead_pid(self):
        # Use a very high PID that's almost certainly not in use
        # (Note: not 100% portable, but for a non-existent PID in Linux, this works)
        assert is_process_alive(999999) is False


class TestServeStop:
    def test_stop_no_pid_file_is_noop(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("serve.PID_FILE", tmp_path / "nope.pid")
        # Should not raise; should print "not running"
        result = cmd_serve_stop()
        captured = capsys.readouterr().out
        assert "not running" in captured.lower() or "未运行" in captured

    def test_stop_kills_daemon_and_removes_pid_file(self, tmp_path, monkeypatch):
        pid_path = tmp_path / "test.pid"
        monkeypatch.setattr("serve.PID_FILE", pid_path)

        # Spawn a long-running subprocess
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            write_pid_file(proc.pid)
            assert read_pid_file() == proc.pid

            cmd_serve_stop()

            # Wait for the process to die (up to 5s)
            deadline = time.time() + 5
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
            assert proc.poll() is not None, "subprocess should have been killed"
            assert not pid_path.exists(), "PID file should have been removed"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_stop_cleans_stale_pid_file(self, tmp_path, monkeypatch, capsys):
        pid_path = tmp_path / "test.pid"
        monkeypatch.setattr("serve.PID_FILE", pid_path)
        # Write a PID that doesn't exist
        write_pid_file(999999)
        assert pid_path.exists()

        cmd_serve_stop()

        assert not pid_path.exists(), "stale PID file should be cleaned"
        captured = capsys.readouterr().out
        assert "stale" in captured.lower() or "清理" in captured


class TestServeStatus:
    def test_status_no_pid_file_says_stopped(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("serve.PID_FILE", tmp_path / "nope.pid")
        result = cmd_serve_status()
        captured = capsys.readouterr().out
        assert "stopped" in captured.lower() or "未运行" in captured
        assert result == 0  # exit code 0 for "stopped"


class TestServeCLI:
    def test_serve_subcommand_registered(self):
        from nvidia_chat import SUBCOMMANDS
        assert "serve" in SUBCOMMANDS

    def test_serve_help_lists_options(self, capsys):
        from nvidia_chat import main
        import sys
        old_argv = sys.argv
        try:
            sys.argv = ["nvidia_chat.py", "serve", "--help"]
            with pytest.raises(SystemExit):
                main()
            captured = capsys.readouterr()
            # Help should mention --port, --host, --api-key, --background
            for opt in ["--port", "--host", "--api-key", "--background"]:
                assert opt in captured.out, f"missing {opt} in help"
        finally:
            sys.argv = old_argv


class TestDaemon:
    def test_background_mode_creates_pid_file_and_listens(self, tmp_path, monkeypatch):
        pid_file = tmp_path / "serve.pid"
        log_file = tmp_path / "serve.log"
        monkeypatch.setattr("serve.PID_FILE", pid_file)
        monkeypatch.setattr("serve.LOG_FILE", log_file)

        # Pick a free port
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
        s.close()

        env = os.environ.copy()
        env["NVIDIA_API_KEY"] = "test-key-for-daemon-test"
        # The subprocess must honor these paths (env-var override of
        # serve.PID_FILE / serve.LOG_FILE). monkeypatch.setattr only
        # affects the test process, so we pass the paths through the
        # environment as well.
        env["NVIDIA_CHAT_PID_FILE"] = str(pid_file)
        env["NVIDIA_CHAT_LOG_FILE"] = str(log_file)

        # Resolve nvidia_chat.py path from this test's location, NOT a
        # hardcoded absolute path (CI checks out the repo at
        # $GITHUB_WORKSPACE, not /home/workspace/...).
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cli_path = os.path.join(repo_root, "nvidia_chat.py")

        proc = subprocess.Popen(
            [sys.executable, cli_path, "serve", "--background",
             "--port", str(free_port), "--host", "127.0.0.1"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=repo_root,
        )

        try:
            # Wait for PID file (up to 5s)
            deadline = time.time() + 5
            while time.time() < deadline:
                if pid_file.exists():
                    break
                time.sleep(0.1)
            assert pid_file.exists(), "PID file should have been created"

            # The daemon should be listening
            deadline = time.time() + 5
            listening = False
            resp = None
            while time.time() < deadline:
                try:
                    conn = HTTPConnection("127.0.0.1", free_port, timeout=1)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    if resp.status == 200:
                        listening = True
                        break
                except (ConnectionRefusedError, OSError):
                    time.sleep(0.1)
            assert listening, "daemon did not start listening"
            body = json.loads(resp.read())
            assert body["status"] == "ok"
        finally:
            # Clean up: send SIGTERM, then SIGKILL if needed
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
