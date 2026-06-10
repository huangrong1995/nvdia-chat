"""OpenAI-compatible HTTP proxy for NVIDIA models.

Forwards requests from OpenAI-format clients to NVIDIA's API. Pure
passthrough: model names, request bodies, and SSE chunks are forwarded
verbatim. Adds process management (foreground/daemon), auth gating,
and a tiny health endpoint.

No new dependencies — uses only Python 3.10+ stdlib.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PID_FILE = Path.home() / ".nvidia_chat" / "serve.pid"
LOG_FILE = Path.home() / ".nvidia_chat" / "serve.log"


class _ProxyHandler(BaseHTTPRequestHandler):
    """Routes OpenAI-format requests to NVIDIA, with auth + access log."""

    # Suppress default per-request stderr logging (we do our own).
    def log_message(self, format, *args):
        pass

    # ────────── routing ──────────

    def do_GET(self):
        self.server.request_count += 1
        if self.path == "/":
            self._status_page()
        elif self.path == "/health":
            self._health()
        elif self.path == "/v1/models":
            self._proxy_models()
        else:
            self._send_error(404, "client_error", f"not found: {self.path}")

    def do_POST(self):
        self.server.request_count += 1
        if self.path == "/v1/chat/completions":
            self._proxy_chat()
        elif self.path in ("/", "/health", "/v1/models"):
            # Known path, wrong method — return 405 with Allow header
            self._send_error_with_allow(405, "method_not_allowed", f"method not allowed: POST {self.path}", "GET")
        else:
            self._send_error(404, "client_error", f"not found: {self.path}")

    # ────────── placeholders (filled in by later tasks) ──────────

    def _check_auth(self) -> bool:
        # Implemented in Task 3
        return True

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
        # Implemented in Task 4
        self._send_error(501, "not_implemented", "models proxy not yet implemented")

    def _proxy_chat(self):
        # Implemented in Task 5
        self._send_error(501, "not_implemented", "chat proxy not yet implemented")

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


class ServeServer(ThreadingHTTPServer):
    """ThreadingHTTPServer subclass that holds the API client + auth state."""

    def __init__(self, host: str, port: int, api_key: str = ""):
        super().__init__((host, port), _ProxyHandler)
        self.api_key = api_key
        self.start_time = time.time()
        self.request_count = 0
        # localhost_only is set on the handler via the host argument
        # (checked in _check_auth in Task 3)
