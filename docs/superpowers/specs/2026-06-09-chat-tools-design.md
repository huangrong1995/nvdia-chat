# Chat Tools (Function Calling) Design

**Date:** 2026-06-09
**Status:** Draft (pending user review)
**Author:** Brainstorming session with hrong
**Related roadmap item:** `[ ] chat --tools — 工具调用(function calling)` from `README.md`

## Context & Motivation

The `nvidia_chat` CLI is currently a stateless API client. When the user asks the LLM a question about the project (e.g., "what does `api.py` do?"), the LLM has no access to the local filesystem and answers with a generic "I don't have access to your local files." The user wants the tool to expose a sandboxed set of filesystem operations so the LLM can read and (with confirmation) write project files.

This was already on the project roadmap as `chat --tools — 工具调用(function calling)`. NVIDIA's chat completions API supports OpenAI-style function calling via a `tools` array in the request body; assistant responses can include `tool_calls`; the client executes the tools and feeds results back as `role: "tool"` messages.

## Goals

1. Add a `--tools` flag to the `chat` subcommand that gives the LLM read access to the current working directory plus write access to the same scope, with per-call confirmation.
2. Keep the existing `chat` behavior 100% intact when `--tools` is not passed (74 existing tests must continue to pass).
3. Keep the implementation cleanly layered: transport (api.py) / execution (tools.py) / UI (nvidia_chat.py).
4. Be safe: sandbox all file access to a single root, require user confirmation for every write, cap tool calls per turn to prevent runaway cost/loops.

## Example Session

```
$ cd ~/projects/nvidia_chat
$ python nvidia_chat.py chat --tools
❯ 我这个项目里 cmd_chat 是怎么走工具循环的?

───────────────────────────── 🔧 read_file nvidia_chat.py ─────────────────────────────
🔧 read_file nvidia_chat.py  ✓ (957 行)

🤖 AI  在 nvidia_chat.py 第 599 行的 cmd_chat 函数里,顶部会判断 args.tools:
  - 如果启用,调用 tools.py 的 run_tool_loop(...)
  - 否则走原来的非流式/流式 chat 路径

❯ 把 README 里的 chat 部分加一段 --tools 的说明

───────────────────────────── 工具调用: edit_file ─────────────────────────────
文件: README.md
--- README.md (before)
+++ README.md (after)
@@ -100,6 +100,12 @@
 ...

确认写入? [Y/n/c=查看完整内容]: █   ← 用户直接回车
✓ 已写入 README.md (12 行变更)

🤖 AI  已经更新 README 的 chat 章节,新增了 --tools 用法说明。
```

## Non-Goals (YAGNI)

- **No `run_command` / shell execution.** Out of scope for v1; the user explicitly rejected it. Easy to add later behind the same sandbox if needed.
- **No multi-directory roots** (e.g. `--tools-root a --tools-root b`). Single cwd is enough for v1.
- **No persistent tool memory across sessions.** Each `chat` invocation starts fresh; `/save` and `/resume` only persist message history, not tool state.
- **No streaming tool calls.** `--tools` forces non-streaming (see §6).
- **No custom tool registration by the user.** The 6 built-in tools are the entire toolset for v1.

## User-Facing Behavior

### Activation

```bash
python nvidia_chat.py chat --tools
```

When `--tools` is passed:
- The chat loop runs in "tool mode" (see §6).
- `args.stream` is forced to `False` (with a one-line notice).
- The 6 filesystem tools below are exposed to the LLM.

When `--tools` is **not** passed, behavior is byte-for-byte identical to the current implementation.

### Toolset

| Tool | Purpose | Confirmation? |
|---|---|---|
| `read_file(path)` | Read full file (truncated at 200 lines) | No |
| `list_dir(path=".")` | List directory contents (non-recursive) | No |
| `search_files(pattern, path=".")` | Glob match for file paths | No |
| `grep_files(pattern, path=".", glob=None)` | Regex search with line numbers | No |
| `write_file(path, content)` | Create or overwrite file | **Yes** (default y) |
| `edit_file(path, old_text, new_text)` | find-and-replace in existing file | **Yes** (default y) |

### Transparency (UI)

Each tool call prints a single line in the chat UI before execution:
```
🔧 read_file src/api.py
```
Color: dim gray. On success/failure, append a trailing marker:
```
🔧 read_file src/api.py  ✓ (143 行)
🔧 edit_file src/api.py  ✗ old_text 在 2 处匹配
```

For write operations, the preview shown before the y/n prompt is described in §5.

## Architecture

### File Layout

```
nvidia_chat/
├── nvidia_chat.py     # cmd_chat: top of loop, branch on args.tools
├── api.py             # NVIDIAAPI.chat(): add tools: list | None = None
├── tools.py           # ← NEW (~200 lines)
│   ├── TOOL_DEFINITIONS      # OpenAI-format schema list
│   ├── _resolve_path()       # sandbox check
│   ├── _read_file/_list_dir/_search_files/_grep_files/_write_file/_edit_file
│   ├── ToolExecutor          # single-call execution + write confirm
│   └── run_tool_loop()       # the function-calling loop
├── cli_io.py          # (unchanged) — used for color() / print_section()
├── config.py          # (unchanged)
├── tests/
│   ├── test_tools.py  # ← NEW (~200 lines)
│   ├── test_chat.py   # +1-2 cases for --tools e2e
│   └── ...            # existing 74 tests untouched
```

### Responsibilities

- **`api.py` — Transport only.** Add one optional parameter: `chat(..., tools: list | None = None)`. The field is passed through to the JSON payload verbatim when non-None. No tool execution logic.
- **`tools.py` — Execution & orchestration.** Owns: tool schema, sandbox path resolution, individual tool implementations, write confirmation, and the multi-iteration loop. Knows nothing about CLI input parsing or argparse.
- **`nvidia_chat.py` — UI.** Parses `--tools`, instantiates the executor with `Path.cwd()`, branches the main loop:
  - With `--tools`: calls `run_tool_loop(api, model, messages, max_iters=5)` instead of the existing `api.chat()`.
  - Without `--tools`: existing logic byte-for-byte unchanged.

### Sandbox Design

`tools.py` exposes a top-level function `make_executor(root: Path) -> ToolExecutor` that captures the sandbox root at startup (locked to the directory the user invoked `chat` from). All six tools call `_resolve_path(user_path)` before any filesystem access:

```python
def _resolve_path(user_path: str, root: Path) -> Path:
    """Resolve user_path relative to root; raise PathOutsideRoot if it escapes."""
    candidate = (root / user_path).resolve()  # resolve() also follows symlinks
    if not candidate.is_relative_to(root.resolve()):
        raise PathOutsideRoot(f"路径 '{user_path}' 在项目根之外,无法访问")
    return candidate
```

The `root` is locked at chat startup (`Path.cwd()` at the moment `--tools` is parsed). Subprocesses that `os.chdir()` later cannot break the sandbox because the executor holds its own resolved root.

`_resolve_path` is the **single chokepoint** for all filesystem access. Every read or write passes through it. Tested independently in `TestResolvePath`.

## Tool Definitions

```python
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文件完整内容。文件 > 200 行时只返回前 200 行 + 提示后续可用 grep_files 分段读。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对于项目根的路径,如 'src/api.py'"},
                },
                "required": ["path"],
            },
        },
    },
    # ...list_dir, search_files, grep_files, write_file, edit_file — see brainstorming
]
```

Full schemas are in the brainstorming transcript; the v1 implementation should match those names, descriptions, and required-field lists exactly (they were tuned for LLM clarity).

## Write Confirmation UX

### `edit_file` — unified diff

```
───────────────────────────── 工具调用: edit_file ─────────────────────────────
文件: src/api.py
--- src/api.py (before)
+++ src/api.py (after)
@@ -10,7 +10,7 @@
 def foo():
-    return 1
+    return 2

确认写入? [Y/n/c=查看完整内容]: █
```

Generated via `difflib.unified_diff`. The user types:
- **Enter** (or `y`) → execute.
- `n` → cancel, send `"用户拒绝写入。修改未应用。"` back to the LLM.
- `c` → print the full diff (no truncation), then re-prompt.
- `Ctrl-C` → treated as cancellation (same as `n`).

### `write_file` — content preview

```
───────────────────────────── 工具调用: write_file ─────────────────────────────
文件: src/new_module.py (新建, 87 行)
  1  """New module docstring."""
  2  from typing import List
  3
  4  def hello() -> str:
  ... (前 30 行,共 87 行)
输入 c 查看完整,直接回车确认写入, n 取消: █
```

If the file already exists, prefix with `将覆盖现有文件 (M 行)`.

For files > 50 lines, show the first 30 lines + a "...(共 N 行,输入 c 查看完整)..." note. Below 50 lines, show the full file. Same `y` / `n` / `c` / `Ctrl-C` semantics as `edit_file`.

## Function-Calling Loop

Note: `api.chat()` returns a wrapper `{"response": <body>, "http_code", "elapsed", "time_ttfb"}`; the OpenAI-format body lives at `["response"]`. The pseudocode below uses the already-unwrapped body for clarity — actual code unwraps once at the top of each call.

```
run_tool_loop(api, model, messages, *, max_iters=5, root=Path.cwd()) -> tuple[list, str]:
    """
    Returns (updated_messages, final_assistant_text).
    Raises nothing — all errors are caught and reported inline.
    """
    executor = make_executor(root)
    summary_requested = False

    for iter_idx in range(max_iters):
        wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS)
        body = wrapped.get("response", {})

        if not (body.get("choices") and "message" in body["choices"][0]):
            return messages, f"(API 错误,工具循环终止:{wrapped.get('http_code', '?')})"

        assistant_msg = body["choices"][0]["message"]
        tool_calls = assistant_msg.get("tool_calls") or []

        # No tool calls → final answer
        if not tool_calls:
            return messages, assistant_msg.get("content") or ""

        # Record the assistant's tool-call message
        messages.append({
            "role": "assistant",
            "content": assistant_msg.get("content"),
            "tool_calls": [_normalize_tool_call(tc) for tc in tool_calls],
        })

        # Execute each tool call (sequential), append results
        for tc in tool_calls:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"])
            result = executor.execute(name, args)   # returns string, never raises
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    # max_iters exhausted: ask LLM to summarize
    messages.append({
        "role": "user",
        "content": "(系统提示:工具调用次数已达上限。请基于已读到的内容直接给出最终答案,不再调用工具。)",
    })
    wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS)
    body = wrapped.get("response", {})
    if body.get("choices"):
        return messages, body["choices"][0]["message"].get("content") or ""
    return messages, "(达到工具调用上限,且总结请求失败)"
```

### Key decisions

- **Multiple `tool_calls` in one response are executed sequentially**, not in parallel. Each gets its own `role: "tool"` message appended in the same iteration.
- **`tool_calls` are normalized** to the canonical OpenAI shape (id, type="function", function.name/arguments) before appending, so resumes from `--save` round-trip cleanly.
- **If the LLM returns both `content` and `tool_calls` in the same response** (e.g. "Let me check that file…" + a tool call), the content is **discarded** — the assistant message in `messages` keeps `content=null` and only carries `tool_calls`. Rationale: the LLM's text was a transitional utterance, and mixing it with the tool result would confuse the next round. The user still sees the discarded text in the chat UI as a dim inline echo.
- **`/save` and `/resume` work transparently** — the entire message dicts (including `tool_calls` and `tool_call_id`) are JSON-serializable. No special handling needed.
- **No streaming.** The `api.chat()` call inside the loop is always non-streaming. `args.stream` is ignored while in tool mode (set to `False` at the start of `run_tool_loop`).
- **Iteration cap is 5, then summarize** (per user's choice during brainstorming). The summary request appends a `role: "user"` nudge because `role: "system"` is filtered to a single first message by some OpenAI-compatible APIs (including NVIDIA's). A user-role nudge is universally accepted.
- **API errors (4xx/5xx) exit the loop immediately.** The error message is printed to the chat UI in red; the failed assistant turn is **not** appended to `messages` (avoids poisoning the next round). `run_tool_loop` returns `(messages, "(API 错误: <msg>)")` and the chat loop displays that string.

## Error Handling

| Scenario | Behavior | What LLM sees |
|---|---|---|
| Unknown tool name | Skip execution | `"Error: 未知工具 'foo_bar'"` |
| Missing/invalid tool args | Skip execution | `"Error: 缺少必需参数 'path'"` |
| Path escapes sandbox | Skip execution | `"Error: 路径 'xxx' 在项目根之外,无法访问"` |
| File not found | Skip execution | `"Error: 文件不存在: src/api.py"` |
| Permission denied | Skip execution | `"Error: 权限被拒绝: ..."` |
| Binary file | Skip execution | `"Error: 是二进制文件,无法读取"` |
| `grep_files` no match | Return empty | `"无匹配"` |
| `read_file` > 200 lines | Truncate | first 200 lines + `"\n...(共 N 行)"` |
| User denies write | Return denial | `"用户拒绝写入。修改未应用。"` |
| API 4xx/5xx | Exit loop | (assistant msg NOT appended; error printed to chat UI) |
| `edit_file` 0 matches | Return error | `"old_text 未在文件中找到,请用 read_file 重新读取"` |
| `edit_file` >1 matches | Return error | `"在 N 个位置找到匹配,请提供更多上下文让 old_text 唯一"` |
| `write_file` overwriting | Show notice | `(将覆盖现有文件 (M 行))` prefix in preview |
| `Ctrl-C` in y/n prompt | Treated as denial | Same as "user denied" |
| `Ctrl-C` in tool execution | `KeyboardInterrupt` escapes loop | Chat top-level handler catches it |
| 5 iters exhausted + summary | One final API call | (no special tool result; LLM just answers) |

**Rule: all errors are returned to the LLM as strings, never raised out of `run_tool_loop`.** This lets the LLM self-correct (read the file again with the right path, try a different glob, etc.) and keeps the loop robust.

### `edit_file` matching rules

- `old_text` is searched **literally** (no regex) using `str.find`. No fuzzy matching.
- If exactly 1 match: replace that one occurrence.
- If 0 matches: return error string, do not modify file.
- If >1 matches: return error string listing the count, do not modify file. (LLM must provide a more specific `old_text`.)
- `new_text == old_text` is allowed (no-op write) but still goes through confirmation.

### `grep_files` safety

- Use `re.compile(pattern).finditer(line)` per-line, never `re.findall` over the whole file.
- Per-file hard cap: **1 MB**. Files larger are skipped with a message.
- Global cap: **100 matches total**. After hitting it, append `"(已截断,前 100 个匹配)"` and stop searching.

## Testing Strategy

### `tests/test_tools.py` (new, ~200 lines)

| Class | Cases |
|---|---|
| `TestResolvePath` | relative path resolves; absolute path inside root works; `../etc/passwd` raises; symlink pointing outside root raises; root itself resolves to itself |
| `TestReadFile` | normal read; missing file error; 200-line truncation; binary file error |
| `TestListDir` | normal list; empty dir; missing dir error |
| `TestSearchFiles` | `**/*.py` matches recursive; no match; path filter scopes search |
| `TestGrepFiles` | simple regex match; `glob` filter; >100 matches truncated; >1MB file skipped |
| `TestWriteFile` | new file (y); overwrite (y, shows notice); cancel (n); `Ctrl-C` (denial); default-Enter = y |
| `TestEditFile` | 1 match succeeds; 0 matches errors; >1 matches errors; large diff shows `c` option |
| `TestRunToolLoop` | mock `api.chat` returns `tool_calls` → verify `messages` accumulate + tools execute; LLM returns text → loop exits with that text; API error → loop returns error string |
| `TestLoopLimits` | 5 iters with persistent tool calls → summary request fires; 3 tool_calls in one response → all executed, all results appended |
| `TestStreamOverride` | `run_tool_loop` ignores `args.stream`; `cmd_chat` with `--tools --stream` forces `args.stream = False` and prints notice |

### `tests/test_chat.py` (existing, +1-2 cases)

- End-to-end: `cmd_chat(["--tools"])` with mocked api returning a tool_call, then a final text response. Verify final text is printed and messages are correct.
- `/save` and `/resume` round-trip preserves `tool_calls` and `tool_call_id` fields.

### Mocking conventions

- File tests: use `tmp_path` pytest fixture.
- Confirm prompt: monkey-patch `builtins.input` with a list of canned answers.
- Loop tests: monkey-patch `api.chat` to return the **full wrapper** shape `{"response": {"choices": [...]}, "http_code": 200, ...}` — i.e. what real `api.chat()` would return. Don't return the bare OpenAI body; the loop reads from the wrapper.
- **All tests are offline.** No network. No `NVIDIA_API_KEY` required. CI matrix (3.10/3.11/3.12) continues to pass without secrets.

### CI impact

- `.github/workflows/test.yml` runs pytest in the existing matrix. The new test file is picked up automatically by the `python -m pytest tests/` invocation.
- No new dependencies. `difflib`, `pathlib`, `re`, `json` are all stdlib.

## Open Questions / Future Work

- **Tool registration by the user** (e.g. allow `chat --tools=tools.json` to load custom tool defs). Defer until there's demand.
- **`run_command` tool** behind a whitelist + per-call confirm. Defer; easy to add to `tools.py` if/when needed.
- **Streaming tool calls** (delta-parse `tool_calls.arguments` from SSE chunks). Defer; current non-streaming approach is correct and simpler.
- **Multi-root sandboxes** (`--tools-root a --tools-root b`). Defer; single cwd is the 80% case.
- **Persistent tool memory** across sessions. Out of scope; LLM re-reads on each session.

## Acceptance Criteria

1. `python nvidia_chat.py chat --tools "..."` can read files from cwd and answer questions about them.
2. `python nvidia_chat.py chat` (without `--tools`) is **byte-for-byte identical** to current behavior. All 74 existing tests pass unchanged.
3. `edit_file` on a project file shows a unified diff and waits for y/n.
4. `write_file` to a new path shows content preview and waits for y/n (default y).
5. A path like `../../../etc/passwd` is rejected with a sandbox error.
6. When the LLM issues 5+ consecutive tool calls, the loop terminates with a final summary from the LLM.
7. CI on Python 3.10/3.11/3.12 passes with the new test file.
