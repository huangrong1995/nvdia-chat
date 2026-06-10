# Serve (OpenAI-Compatible Proxy) Design

**Date:** 2026-06-10
**Status:** Draft (pending user review)
**Author:** Brainstorming session with hrong
**Related roadmap item:** `[x] chat --tools` is done; this covers `[ ] serve — OpenAI 兼容代理(让其他工具用 NVIDIA 模型)` from `README.md`

## Context & Motivation

`nvidia_chat` is currently a CLI for chatting with NVIDIA models. The roadmap mentions a `serve` subcommand that would expose NVIDIA models through an **OpenAI-compatible HTTP endpoint** so that any tool supporting "OpenAI API" (Aider, Cline, Cursor, Continue, Open WebUI, etc.) can use NVIDIA models by pointing at this local server.

NVIDIA's API is already mostly OpenAI-shaped (`/v1/chat/completions`, `/v1/models`, etc.), so the proxy is mostly a thin HTTP shim that:
1. Accepts OpenAI-format requests from clients
2. Forwards them to `https://integrate.api.nvidia.com/v1/...`
3. Returns NVIDIA's OpenAI-format responses back to the client

Plus process management (foreground/daemon), auth gating, and a tiny health endpoint.

## Goals

1. Add a `serve` subcommand that starts a local HTTP proxy speaking OpenAI's API, on `http://127.0.0.1:8000` by default.
2. Support 4 endpoints: `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (with SSE streaming).
3. Run as a foreground process by default, with `--background` for daemonization. Provide `serve stop` and `serve status` sub-actions.
4. Default to localhost-only (no auth). When bound to `0.0.0.0` or non-loopback, require `--api-key` and a `Bearer` header from clients.
5. Pure passthrough: don't mangle model names, request/response bodies, or SSE chunks. Add zero product logic on top of NVIDIA's API.
6. Zero new dependencies — use only Python 3.10+ stdlib (`http.server`, `socketserver`, `signal`, `urllib`).

## Non-Goals (YAGNI)

- **No `/v1/embeddings`, `/v1/completions`, `/v1/audio/*`, `/v1/images/*`, fine-tuning endpoints.** The minimum covers ~95% of clients.
- **No model alias system** (`gpt-4` → some NVIDIA model). Pure passthrough.
- **No request/response body persistence, audit log, replay, or rate limiting.** Pass through and log a one-liner per request.
- **No CORS headers.** Target audience is CLI/desktop tools, not browsers.
- **No HTTP/2, no TLS.** Front with nginx/caddy if needed.
- **No multi-key rotation or quota tracking.**
- **No graceful in-flight drain on SIGTERM** — in-flight SSE streams are truncated. Clients must reconnect. (Documented.)
- **No Windows `--background` support.** Daemon mode is POSIX-only (double-fork); Windows users get an explicit "not supported" error.

## User-Facing Behavior

### Activation

```bash
# Foreground (default)
python nvidia_chat.py serve

# Custom port
python nvidia_chat.py serve --port 9000

# Daemon mode
python nvidia_chat.py serve --background

# External access (requires --api-key)
python nvidia_chat.py serve --host 0.0.0.0 --api-key secret123

# Stop a daemon
python nvidia_chat.py serve stop

# Check daemon status
python nvidia_chat.py serve status
```

### Output (foreground startup)

```
🚀 OpenAI 兼容代理已启动: http://127.0.0.1:8000/v1
📊 状态页: http://127.0.0.1:8000/
🛑 Ctrl-C 停止
2026-06-10 12:34:56 INFO  Listening on 127.0.0.1:8000 (no auth)
2026-06-10 12:34:56 INFO  Endpoints: /, /health, /v1/models, /v1/chat/completions
```

### Output (access log, one line per request)

```
2026-06-10 12:35:01 127.0.0.1 POST  /v1/chat/completions  200  1.234s
2026-06-10 12:35:05 127.0.0.1 GET   /v1/models              200  0.012s
2026-06-10 12:35:10 10.0.0.5  POST  /v1/chat/completions  401  0.001s
```

## Architecture

### File Layout

```
nvidia_chat/
├── nvidia_chat.py     # + cmd_serve handler (start/stop/status), _add_serve_args
├── serve.py           # ← NEW (~300 lines)
│   ├── PID_FILE = Path.home() / ".nvidia_chat" / "serve.pid"
│   ├── LOG_FILE = Path.home() / ".nvidia_chat" / "serve.log"
│   ├── _check_auth(handler) -> bool
│   ├── _log_access(handler, status, elapsed)
│   ├── _proxy_chat(handler, body) → handles stream & non-stream
│   ├── _proxy_models(handler)
│   ├── _health(handler)
│   ├── _status_page(handler)
│   ├── ProxyHandler(BaseHTTPRequestHandler)
│   ├── ServeServer(ThreadingHTTPServer)
│   ├── cmd_serve_start(args) → foreground entry
│   ├── cmd_serve_stop() → SIGTERM the daemon
│   ├── cmd_serve_status() → check PID + /health
│   └── daemonize() → double-fork + setsid + redirect stdio
├── api.py             # (unchanged) — serve.py reuses NVIDIAAPI
├── tools.py           # (unchanged)
└── tests/test_serve.py  # ← NEW (~280 lines)
```

### Responsibilities

- **`serve.py`** — HTTP proxy: routing, auth, SSE streaming passthrough, PID lifecycle, daemonization, logging.
- **`api.py`** — Unchanged. `NVIDIAAPI` is shared across requests (stateless after `__init__`).
- **`nvidia_chat.py`** — argparse + 3 sub-actions under one `serve` subcommand: `start` (default), `stop`, `status`.

## Endpoints

### Routing Table

| Path | Method | Auth | Purpose |
|---|---|---|---|
| `/` | GET | none | Status page: HTML with server URL, auth mode, uptime, request count |
| `/health` | GET | none | `{"status": "ok", "uptime": 12.3}` — used by `serve status` and external monitors |
| `/v1/models` | GET | gated by host | List models via `NVIDIAAPI.get_models()` (reuses 5-min disk cache) |
| `/v1/chat/completions` | POST | gated by host | Chat completion, supports `stream: true` (SSE) |
| any other | any | — | 404 `{"error": {"message": "not found: <path>", "type": "client_error"}}` |
| wrong method | — | — | 405 with `Allow` header |

### `POST /v1/chat/completions` (the core)

**Non-stream (`stream: false` or absent):**
1. Read body, parse JSON.
2. Validate `model` and `messages` are present.
3. Call `api.chat(payload)` — same path as the `chat` CLI subcommand.
4. Return NVIDIA's response body verbatim with `Content-Type: application/json`.

**Stream (`stream: true`):**
1. Same body parse + validation.
2. Set response headers:
   ```
   HTTP/1.1 200 OK
   Content-Type: text/event-stream
   Cache-Control: no-cache
   Transfer-Encoding: chunked
   ```
3. Iterate `api._chat_stream(payload)`, writing each chunk to `wfile`:
   ```python
   for chunk in api._chat_stream(payload):
       self.wfile.write(chunk)
       self.wfile.flush()
   ```
4. Each `chunk` is already in SSE format from NVIDIA (`data: {...}\n\n` or `data: [DONE]\n\n`). **Zero processing.**

### Error Responses

All errors return a body shaped like `{"error": {"message": "...", "type": "..."}}` so OpenAI client libraries can parse them.

| Scenario | Status | Body |
|---|---|---|
| Path not found | 404 | `{"error": {"message": "not found: <path>", "type": "client_error"}}` |
| Method not allowed | 405 | `{"error": {"message": "method not allowed", "type": "client_error"}}` + `Allow` header |
| Auth failure (external + missing/wrong key) | 401 | `{"error": {"message": "invalid or missing API key", "type": "auth_error"}}` + `WWW-Authenticate: Bearer` |
| Body is not valid JSON | 400 | `{"error": {"message": "invalid JSON: <err>", "type": "client_error"}}` |
| Missing `model` or `messages` | 400 | `{"error": {"message": "missing required field: <name>", "type": "client_error"}}` |
| Body > 10 MB | 413 | `{"error": {"message": "request body too large", "type": "client_error"}}` |
| POST without `Content-Length` (chunked) | 411 | `{"error": {"message": "Content-Length required", "type": "client_error"}}` |
| NVIDIA returns 4xx/5xx | **as-is** | NVIDIA's body |
| Connection error to NVIDIA (curl exit 7/28/etc.) | 502 | `{"error": {"message": "upstream unreachable: <err>", "type": "upstream_error"}}` |
| Internal error (unexpected exception) | 500 | `{"error": {"message": "internal: <err>", "type": "server_error"}}` |
| Client disconnects mid-stream | — | Catch `BrokenPipeError`, log, return silently |

**Why forward NVIDIA's 4xx/5xx verbatim:** clients need to see real upstream errors (`"model not found"` vs `"rate limited"`). The proxy doesn't editorialize.

**Why check auth before reading body:** saves bandwidth and prevents malicious large-body DoS.

## Auth

### Decision Matrix

| Bind host | Auth required? |
|---|---|
| `127.0.0.1` or `::1` (loopback) | **No** — always allowed |
| Any other host (`0.0.0.0`, LAN IP, etc.) | **Yes** — `Authorization: Bearer <key>` must match `--api-key` |

### Implementation

```python
import hmac

def _check_auth(self) -> bool:
    if self.server.localhost_only:
        return True
    expected = self.server.api_key
    if not expected:
        # Server was started bound to 0.0.0.0 without --api-key.
        # Treat as a misconfiguration; refuse all external traffic.
        return False
    auth = self.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth[7:], expected)
```

`localhost_only` is a boolean set on the `ServeServer` instance at startup, based on the parsed `--host` argument:
- `127.0.0.1` or `::1` → `localhost_only = True`
- anything else (`0.0.0.0`, LAN IP, hostname) → `localhost_only = False`

- `hmac.compare_digest` prevents timing attacks (constant-time string comparison).
- If `host != loopback` AND `--api-key` was not provided at startup, the server refuses all external traffic. This is a misconfiguration guard.
- Client tools (Aider, Cline, etc.) typically require an `OPENAI_API_KEY` env var but don't validate its content against the upstream — they just send it as a Bearer token. Users can put any non-empty string in `OPENAI_API_KEY` when pointing at this proxy.

### Shared `NVIDIAAPI` Instance

`ServeServer.__init__` creates **one** `NVIDIAAPI` instance from the configured key at startup and reuses it across all requests. The class is stateless after construction (no per-request state), so sharing is safe and saves a tiny amount of setup time per request. If a future feature needs per-request key rotation, that can be added without breaking this design.

## Process Management

### Sub-actions

```bash
serve               # = serve start
serve start [...]   # explicit
serve stop          # SIGTERM the daemon
serve status        # check PID + /health
```

### Foreground flow

```
1. Parse args
2. Build ServeServer(api=NVIDIAAPI(...), host, port, api_key)
3. server.server_bind() + server.server_activate()
   → OSError(EADDRINUSE)? Print "port <port> already in use" + exit 1
4. Register SIGINT + SIGTERM → server.shutdown()
5. Print startup banner (URL, endpoints, auth mode)
6. server.serve_forever()  # blocks main thread
7. KeyboardInterrupt / SIGTERM → server.shutdown() → server_close() → exit 0
```

### Background (daemon) flow

Standard double-fork for POSIX daemonization. The parent process exits before any port-binding happens, so port conflicts surface as a silent daemon death — the user discovers it via `serve status` or by reading `LOG_FILE`. This is acceptable for v1 (a tiny race window) and avoids the complexity of pre-fork port probing.

```
parent: original process (interactive terminal)
  └─ daemonize():
       ├─ fork #1
       │     ├─ parent: exit 0  (user gets prompt back)
       │     └─ child (intermediate)
       │           ├─ setsid()  # new session, detach from controlling tty
       │           └─ fork #2
       │                 ├─ intermediate: exit
       │                 └─ grandchild (real daemon)
       │                       ├─ redirect stdin → /dev/null
       │                       ├─ redirect stdout → LOG_FILE (append, line-buffered)
       │                       ├─ redirect stderr → LOG_FILE (append)
       │                       ├─ build ServeServer
       │                       ├─ bind port
       │                       │     → OSError(EADDRINUSE)? log to LOG_FILE + exit 1
       │                       ├─ write PID_FILE (single line: own PID + "\n")
       │                       ├─ register SIGTERM → server.shutdown() + os.unlink(PID_FILE)
       │                       └─ server.serve_forever()  # blocks
       │
       └─ (parent returns control to terminal; daemon is now a background process)
```

**Why double-fork:** single-fork leaves the daemon as a session leader, which can re-acquire a controlling terminal on certain systems. Double-fork is the POSIX-canonical pattern.

**Race condition (documented):** if port 8000 is already in use, the daemon silently dies after `fork + setsid + redirect stdio + bind`. The user sees their terminal prompt return cleanly (the parent already exited with 0), but the daemon is gone. `serve status` will report "stopped" and the LOG_FILE will contain the bind error. This is acceptable for v1.

### `serve stop` flow

```
1. Read PID_FILE
2. Missing → print "not running" + exit 0
3. Present:
   a. pid = int(content.strip())
   b. os.kill(pid, 0)  # probe, doesn't kill
   c. Not alive → unlink PID_FILE, print "stale pid cleaned" + exit 0
   d. Alive → os.kill(pid, SIGTERM)
   e. poll every 1s for up to 5s for process exit
   f. Still alive after 5s → os.kill(pid, SIGKILL) — hard kill
   g. unlink PID_FILE
   h. print "stopped (pid <pid>)" + exit 0
```

### `serve status` flow

```
1. Read PID_FILE
2. Missing → print "stopped" + exit 0
3. Present:
   a. pid = int(content.strip())
   b. os.kill(pid, 0)  # probe
   c. Not alive → print "stopped (stale pid at <path>)" + exit 1
   d. Alive:
      - urllib GET http://127.0.0.1:<port>/health with 1s timeout
      - Responds: print "running\n  pid: <pid>\n  port: <port>\n  uptime: <h>\n  requests: <n>\n  /health: ok" + exit 0
      - No response: print "running but /health not responding" + exit 1
```

### Files

| Path | Permissions | Contents |
|---|---|---|
| `~/.nvidia_chat/serve.pid` | `0644` | Daemon PID as a single integer + newline |
| `~/.nvidia_chat/serve.log` | `0644` | Append-only access log + error log + startup messages |

### Port-Conflict Detection

`HTTPServer.server_bind()` raises `OSError(EADDRINUSE)` if the port is taken. Catch it:

```
错误: 端口 8000 已被占用。试试 --port <other>,或先跑 `serve stop`。
```

We do **not** auto-pick another port. The user must decide.

### Stale PID File

When `serve start` finds a PID_FILE whose process is no longer alive, it unlinks the file and continues (with a warning printed to stdout / log).

## Error Handling — Server Lifecycle

| Scenario | Behavior |
|---|---|
| Client disconnects mid-stream | `BrokenPipeError` on `wfile.write()` — catch, log, return |
| 1000 slow clients → OOM | YAGNI for v1. ThreadingHTTPServer uses 1 thread per connection (~8MB stack each). Document "家用/小团队" limit. |
| `~/.nvidia_chat/` not writable | `open(PID_FILE, "w")` raises `PermissionError` → print error + exit 1 |
| Disk full | Same as above |
| Two daemons start on same port | First succeeds, second gets EADDRINUSE → exits 1 |
| Daemon crashes (segfault/OOM) | PID_FILE stale → next `serve start` cleans it up |
| SIGHUP | Ignored (no config reload in v1) |
| SIGTSTP (Ctrl-Z) on foreground | Default OS behavior (pause). Daemon ignores. |
| in-flight SSE stream at SIGTERM | `shutdown()` then immediate `os._exit(0)` — in-flight streams truncated. Clients must reconnect. (Documented.) |
| Network failure mid-stream | `api._chat_stream` already has timeout + retry. If all retries fail, raises. Handler catches, sends 502, closes connection. |
| CORS | YAGNI. CLI/desktop tools don't need it. |

## Testing Strategy

`tests/test_serve.py` (new, ~280 lines):

| Test Class | Coverage |
|---|---|
| `TestRouting` | 4 endpoints respond correctly; 404 for unknown; 405 for wrong method |
| `TestAuth` | localhost no auth OK; external no key → 401; wrong key → 401; correct key → 200 |
| `TestChatNonStream` | Forwards body to NVIDIA, returns NVIDIA's body verbatim |
| `TestChatStream` | 5 mock chunks reach client byte-for-byte; `[DONE]` sentinel forwarded |
| `TestChatErrors` | NVIDIA 4xx → proxy 4xx; NVIDIA 5xx → proxy 5xx; connection error → 502 |
| `TestModelsProxy` | Returns `{"object": "list", "data": [...]}` |
| `TestBodyLimits` | 11MB body → 413; missing Content-Length on POST → 411; non-JSON → 400 |
| `TestHealth` | 200 + `{"status": "ok", "uptime": <float>}` |
| `TestStatusPage` | GET / returns HTML-ish with "OpenAI-compatible" text |
| `TestRequestCount` | After N requests, /health reports N |
| `TestPIDLifecycle` | subprocess start → PID file exists → SIGTERM → PID file gone + process dead |
| `TestStopCommand` | `cmd_serve_stop()` sends SIGTERM to correct PID; cleans stale files |

### Test Infrastructure

```python
@pytest.fixture
def server(monkeypatch):
    """Spin up a real ServeServer on 127.0.0.1:0, return (server, port)."""
    from serve import ServeServer

    # Mock NVIDIAAPI so tests don't hit the network
    monkeypatch.setattr(NVIDIAAPI, "chat", lambda *a, **kw: {...})
    monkeypatch.setattr(NVIDIAAPI, "_chat_stream", lambda *a, **kw: iter([...]))
    monkeypatch.setattr(NVIDIAAPI, "get_models", lambda *a, **kw: {"object": "list", "data": []})

    srv = ServeServer(host="127.0.0.1", port=0, api=None, api_key="")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)
```

### CI Impact

- New tests added to existing pytest matrix.
- No new dependencies (all stdlib: `http.server`, `socketserver`, `urllib`, `subprocess`, `signal`).
- No network required.
- Tests run in <5 seconds.
- Python 3.10+ (uses `match` is not needed; uses 3.9+ `Path.is_relative_to` only for the test filesystem checks — not new).

## Open Questions / Future Work

- **HTTP/2 support** (httpx + h2). Defer.
- **Request/response body persistence** (audit / replay). Defer.
- **CORS headers** for browser-based tools. Trivial to add later.
- **Multi-key rotation / quota tracking**. Defer.
- **TLS termination**. Front with nginx/caddy.
- **systemd / launchd service file generation**. Document the daemon pattern; let users write their own unit files.
- **Graceful in-flight drain on SIGTERM**. `ThreadingHTTPServer` doesn't expose a clean API; would need custom work.
- **Windows `--background` support**. Defer indefinitely (no fork on Windows).
- **Connection-level timeout** (defense against slow-loris). Defer.

## Acceptance Criteria

1. `python nvidia_chat.py serve` starts a server on `127.0.0.1:8000` and blocks the terminal.
2. `curl http://127.0.0.1:8000/health` returns `200 OK` with `{"status": "ok", "uptime": ...}`.
3. `curl http://127.0.0.1:8000/v1/models` returns `{"object": "list", "data": [...]}` (forwarded from NVIDIA).
4. `curl -X POST http://127.0.0.1:8000/v1/chat/completions -d '{"model":"...","messages":[...]}'` returns an OpenAI-format chat completion.
5. `curl -X POST ... -d '{...,"stream":true}'` returns SSE chunks (`data: ...\n\n`) ending with `data: [DONE]\n\n`.
6. `python nvidia_chat.py serve --background` daemonizes, writes PID to `~/.nvidia_chat/serve.pid`, logs to `~/.nvidia_chat/serve.log`, and returns control to the terminal.
7. `python nvidia_chat.py serve status` reports running + uptime + request count + /health OK.
8. `python nvidia_chat.py serve stop` SIGTERMs the daemon, removes the PID file, returns "stopped".
9. `python nvidia_chat.py serve --host 0.0.0.0` without `--api-key` refuses all external traffic.
10. `python nvidia_chat.py serve --host 0.0.0.0 --api-key X` accepts requests with `Authorization: Bearer X` and rejects without.
11. An OpenAI-compatible client (e.g., Aider with `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`) successfully uses NVIDIA models through the proxy.
12. All 124 existing tests still pass; new tests for `serve.py` are added (~12 test classes, ~30+ test methods).
13. CI on Python 3.10/3.11/3.12 continues to pass with no new dependencies.

## Manual Smoke Test

```bash
# Terminal 1
python nvidia_chat.py serve
# → 🚀 OpenAI 兼容代理已启动: http://127.0.0.1:8000/v1

# Terminal 2
curl http://127.0.0.1:8000/health
# → {"status": "ok", "uptime": 1.234}

curl http://127.0.0.1:8000/v1/models | python3 -m json.tool | head
# → {"object": "list", "data": [{"id": "qwen/qwen3-next-80b-a3b-instruct", ...}, ...]}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen/qwen3-next-80b-a3b-instruct", "messages": [{"role":"user","content":"hi"}]}'
# → {"choices": [{"message": {"role": "assistant", "content": "..."}}], ...}

# Configure Aider / Cline / 任意工具:
#   OPENAI_BASE_URL=http://127.0.0.1:8000/v1
#   OPENAI_API_KEY=<任意非空字符串>
# 然后在工具里用 NVIDIA 模型名,流量走代理

# 停止
# Terminal 1
Ctrl-C
# 或
python nvidia_chat.py serve stop
```
