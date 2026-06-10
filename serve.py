"""OpenAI-compatible HTTP proxy for NVIDIA models.

Forwards requests from OpenAI-format clients to NVIDIA's API. Pure
passthrough: model names, request bodies, and SSE chunks are forwarded
verbatim. Adds process management (foreground/daemon), auth gating,
and a tiny health endpoint.

No new dependencies — uses only Python 3.10+ stdlib.
"""

import json
import hmac
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from api import NVIDIAAPI


PID_FILE = Path(os.environ.get("NVIDIA_CHAT_PID_FILE", str(Path.home() / ".nvidia_chat" / "serve.pid")))
LOG_FILE = Path(os.environ.get("NVIDIA_CHAT_LOG_FILE", str(Path.home() / ".nvidia_chat" / "serve.log")))


class _ProxyHandler(BaseHTTPRequestHandler):
    """Routes OpenAI-format requests to NVIDIA, with auth + access log."""

    # Suppress default per-request stderr logging (we do our own).
    def log_message(self, format, *args):
        pass

    # ────────── routing ──────────

    def do_GET(self):
        self.server.request_count += 1
        if self.path in ("/", "/health"):
            # Public endpoints
            if self.path == "/":
                self._status_page()
            else:
                self._health()
            return
        # Gated paths
        if not self._check_auth():
            self._send_401()
            return
        if self.path == "/v1/models":
            self._proxy_models()
        else:
            self._send_error(404, "client_error", f"not found: {self.path}")

    def do_POST(self):
        self.server.request_count += 1
        if not self._check_auth():
            self._send_401()
            return
        if self.path == "/v1/chat/completions":
            self._proxy_chat()
        elif self.path in ("/", "/health", "/v1/models"):
            # Known path, wrong method — return 405 with Allow header
            self._send_error_with_allow(405, "method_not_allowed", f"method not allowed: POST {self.path}", "GET")
        else:
            self._send_error(404, "client_error", f"not found: {self.path}")

    # ────────── placeholders (filled in by later tasks) ──────────

    def _check_auth(self) -> bool:
        if self.server.localhost_only:
            return True
        # Non-loopback requires a configured API key AND a matching bearer
        if not self.server.api_key:
            return False  # misconfiguration: external bind without --api-key
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        return hmac.compare_digest(auth[7:], self.server.api_key)

    def _log_access(self, status: int, elapsed: float):
        # Wired up in Task 7 (PID lifecycle) when the access log is finalized.
        print(f"  {self.command} {self.path} → {status} ({elapsed:.3f}s)", flush=True)

    def _status_page(self):
        body = b"<h1>OpenAI-compatible proxy</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _health(self):
        uptime = time.time() - self.server.start_time
        # request_count is incremented by do_GET
        body = json.dumps({"status": "ok", "uptime": round(uptime, 3)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy_models(self):
        try:
            data = self.server.api.get_models()
        except Exception as e:
            self._send_error(502, "upstream_error", f"NVIDIA unreachable: {e}")
            return
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy_chat(self):
        # Read body
        cl = self.headers.get("Content-Length")
        if cl is None:
            self._send_error(411, "client_error", "Content-Length required")
            return
        try:
            length = int(cl)
        except ValueError:
            self._send_error(400, "client_error", "invalid Content-Length")
            return
        if length > 10 * 1024 * 1024:
            self._send_error(413, "client_error", "request body too large")
            return
        body_bytes = self.rfile.read(length)

        # Parse JSON
        try:
            payload = json.loads(body_bytes)
        except json.JSONDecodeError as e:
            self._send_error(400, "client_error", f"invalid JSON: {e}")
            return

        # Basic validation
        if not isinstance(payload, dict):
            self._send_error(400, "client_error", "body must be a JSON object")
            return
        if "model" not in payload:
            self._send_error(400, "client_error", "missing required field: model")
            return
        if "messages" not in payload:
            self._send_error(400, "client_error", "missing required field: messages")
            return

        is_stream = bool(payload.get("stream", False))

        if is_stream:
            self._proxy_chat_stream(payload)
        else:
            self._proxy_chat_non_stream(payload)

    def _proxy_chat_non_stream(self, payload: dict):
        try:
            wrapped = self.server.api.chat(**payload)
        except Exception as e:
            self._send_error(502, "upstream_error", f"NVIDIA unreachable: {e}")
            return
        body = wrapped.get("response") or {"error": {"message": "empty upstream response"}}
        status = wrapped.get("http_code", 200)
        # If status is non-2xx, return it as-is
        body_bytes = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)

    def _proxy_chat_stream(self, payload: dict):
        # Set SSE headers
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for chunk in self.server.api._chat_stream(payload, timeout=180):
                self.wfile.write(chunk)
                self.wfile.flush()
        except BrokenPipeError:
            # Client disconnected mid-stream; silently clean up
            return
        except Exception as e:
            # Best-effort error to client; if headers already sent, can't 502
            try:
                err = f"data: {{\"error\": {{\"message\": \"{e}\"}}}}\n\n"
                self.wfile.write(err.encode())
                self.wfile.flush()
            except Exception:
                pass

    # ────────── error helper ──────────

    def _send_error(self, status: int, err_type: str, message: str):
        body = json.dumps({"error": {"type": err_type, "message": message}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_with_allow(self, status: int, err_type: str, message: str, allow: str):
        body = json.dumps({"error": {"type": err_type, "message": message}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Allow", allow)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_401(self):
        body = json.dumps({"error": {"type": "auth_error", "message": "invalid or missing API key"}}).encode()
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ServeServer(ThreadingHTTPServer):
    """ThreadingHTTPServer subclass that holds the API client + auth state."""

    def __init__(self, host: str, port: int, api_key: str = ""):
        super().__init__((host, port), _ProxyHandler)
        self.api = NVIDIAAPI(api_key=api_key) if api_key else NVIDIAAPI()
        self.api_key = api_key
        self.start_time = time.time()
        self.request_count = 0
        self.localhost_only = host in ("127.0.0.1", "::1", "localhost")


# ────────── PID file management ──────────


def read_pid_file() -> Optional[int]:
    """Read the PID from PID_FILE. Returns None if missing or invalid."""
    if not PID_FILE.is_file():
        return None
    try:
        return int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None


def write_pid_file(pid: int) -> None:
    """Write pid to PID_FILE. Creates parent dirs as needed."""
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{pid}\n")


def remove_pid_file() -> None:
    """Remove PID_FILE if it exists. No-op if missing."""
    try:
        PID_FILE.unlink()
    except FileNotFoundError:
        pass


def is_process_alive(pid: int) -> bool:
    """Return True if a process with the given PID is running.

    Uses os.kill(pid, 0) which doesn't send a signal but raises
    ProcessLookupError if the process doesn't exist.
    """
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def send_signal_and_wait(pid: int, sig: int, timeout: float = 5.0) -> bool:
    """Send sig to pid, wait up to timeout seconds for it to exit. Returns True if exited."""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not is_process_alive(pid):
            return True
        time.sleep(0.2)
    return False


def cmd_serve_stop() -> int:
    """Stop the daemon. Returns exit code (0 on success)."""
    pid = read_pid_file()
    if pid is None:
        print("未运行 (no pid file)")
        return 0
    if not is_process_alive(pid):
        print(f"清理 stale pid {pid}")
        remove_pid_file()
        return 0
    print(f"停止 daemon (pid {pid})...")
    if send_signal_and_wait(pid, signal.SIGTERM, timeout=5.0):
        print(f"已停止 (pid {pid})")
    else:
        print(f"5s 内未退出,发送 SIGKILL")
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
    remove_pid_file()
    return 0


def cmd_serve_status() -> int:
    """Print daemon status. Returns 0 if running, 1 otherwise."""
    pid = read_pid_file()
    if pid is None:
        print("stopped")
        return 0
    if not is_process_alive(pid):
        print(f"stopped (stale pid at {PID_FILE})")
        return 1
    # Probe /health
    try:
        import urllib.request
        port = int(os.environ.get("NVIDIA_CHAT_SERVE_PORT", "8000"))
        req = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
        body = req.read().decode()
        print(f"running\n  pid: {pid}\n  port: {port}\n  /health: {body.strip()}")
        return 0
    except Exception as e:
        print(f"running but /health not responding ({e})")
        return 1


def daemonize(pid_file: Path, log_file: Path) -> None:
    """POSIX double-fork to daemonize the current process.

    After this call:
    - The current process is the grandchild (real daemon)
    - stdio is redirected to log_file
    - The original parent process has exited

    The caller is responsible for writing the PID file AFTER this
    function returns (so the PID file holds the daemon's PID, not
    the intermediate parent's).
    """
    import sys

    # First fork: parent exits, child continues
    pid = os.fork()
    if pid > 0:
        # Parent: exit immediately so the user's terminal prompt returns
        os._exit(0)

    # Child: become session leader
    os.setsid()

    # Second fork: prevent reacquiring a controlling tty
    pid = os.fork()
    if pid > 0:
        # Intermediate child: exit
        os._exit(0)

    # Grandchild: the real daemon
    # Redirect stdio
    log_file.parent.mkdir(parents=True, exist_ok=True)
    devnull = os.open(os.devnull, os.O_RDONLY)
    out_fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(devnull, 0)  # stdin
    os.dup2(out_fd, 1)   # stdout
    os.dup2(out_fd, 2)   # stderr
    os.close(devnull)
    os.close(out_fd)
