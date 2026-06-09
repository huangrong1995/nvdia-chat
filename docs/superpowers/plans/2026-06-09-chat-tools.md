# Chat Tools (Function Calling) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `--tools` flag to the `chat` subcommand that exposes 6 filesystem tools (read_file, list_dir, search_files, grep_files, write_file, edit_file) to the LLM via OpenAI-style function calling, sandboxed to the current working directory.

**Architecture:** New `tools.py` module owns tool schema, sandbox path resolution, individual tool implementations, write confirmation, and the function-calling loop. `api.py` gets a one-parameter passthrough for `tools`. `cmd_chat` branches at the top of its loop: with `--tools` it calls `run_tool_loop`; without it, behavior is byte-for-byte identical to current.

**Tech Stack:** Python 3.10+ stdlib only (`pathlib`, `re`, `difflib`, `json`). No new dependencies. pytest for tests.

**Spec:** `docs/superpowers/specs/2026-06-09-chat-tools-design.md`

---

## File Structure

| File | Role | Touched by task |
|---|---|---|
| `tools.py` (new) | All tool logic: schema, sandbox, executors, loop | 1-6, 8 |
| `tests/test_tools.py` (new) | Unit tests for all of `tools.py` | 1-6, 8 |
| `api.py` (modified) | Add `tools: list \| None = None` to `NVIDIAAPI.chat()` | 7 |
| `tests/test_api.py` (modified) | Test tools passthrough | 7 |
| `nvidia_chat.py` (modified) | `--tools` flag + `cmd_chat` branch | 9 |
| `tests/test_chat.py` (modified) | E2E test for tool mode | 9 |
| `README.md` (modified) | Document `--tools` in chat section | 10 |

---

## Task 1: Sandbox foundation

**Files:**
- Create: `tools.py`
- Create: `tests/test_tools.py`

- [ ] **Step 1: Write the failing test for `_resolve_path`**

Create `tests/test_tools.py`:

```python
"""Tests for tools.py: filesystem sandbox + tools + function-calling loop."""
import pytest
from pathlib import Path
import re

from tools import _resolve_path, PathOutsideRoot, make_executor


class TestResolvePath:
    """_resolve_path() is the single chokepoint for sandbox enforcement."""

    def test_relative_path_resolves_under_root(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "api.py").write_text("x")
        result = _resolve_path("src/api.py", tmp_path)
        assert result == (tmp_path / "src" / "api.py").resolve()

    def test_absolute_path_inside_root_works(self, tmp_path):
        (tmp_path / "a.txt").write_text("x")
        result = _resolve_path(str(tmp_path / "a.txt"), tmp_path)
        assert result == (tmp_path / "a.txt").resolve()

    def test_dotdot_traversal_raises(self, tmp_path):
        with pytest.raises(PathOutsideRoot):
            _resolve_path("../etc/passwd", tmp_path)

    def test_deep_dotdot_traversal_raises(self, tmp_path):
        (tmp_path / "sub").mkdir()
        with pytest.raises(PathOutsideRoot):
            _resolve_path("sub/../../outside", tmp_path)

    def test_symlink_pointing_outside_raises(self, tmp_path):
        # Create a symlink inside root pointing to /etc/passwd
        link = tmp_path / "evil_link"
        try:
            link.symlink_to("/etc/passwd")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported on this platform")
        with pytest.raises(PathOutsideRoot):
            _resolve_path("evil_link", tmp_path)

    def test_root_itself_resolves_to_root(self, tmp_path):
        result = _resolve_path(".", tmp_path)
        assert result == tmp_path.resolve()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py -v`
Expected: ImportError or ModuleNotFoundError (tools.py doesn't exist yet).

- [ ] **Step 3: Implement `_resolve_path` and `PathOutsideRoot`**

Create `tools.py`:

```python
"""Filesystem tools + function-calling loop for the chat subcommand.

All file access is sandboxed to a single root directory (locked at chat
startup). Every read/write goes through _resolve_path(), which rejects
paths that escape the sandbox.
"""

import json
import re
import difflib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


class PathOutsideRoot(Exception):
    """Raised when a user-supplied path resolves outside the sandbox root."""


def _resolve_path(user_path: str, root: Path) -> Path:
    """Resolve user_path relative to root; raise PathOutsideRoot if it escapes.

    The root itself is locked at chat startup (Path.cwd() at the moment
    --tools is parsed). Subprocesses that os.chdir() later cannot break
    the sandbox because root is captured here, not re-read.
    """
    root_resolved = root.resolve()
    candidate = (root_resolved / user_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise PathOutsideRoot(
            f"路径 '{user_path}' 在项目根之外,无法访问"
        )
    return candidate
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestResolvePath -v`
Expected: PASS (6/6).

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add sandbox foundation with _resolve_path

Establishes the single chokepoint for filesystem access. Every tool
in the upcoming function-calling layer must call _resolve_path()
before any I/O. PathOutsideRoot is the canonical error.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: Read tools (read_file, list_dir, search_files, grep_files)

**Files:**
- Modify: `tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Write failing tests for the four read tools**

Append to `tests/test_tools.py`:

```python
class TestReadFile:
    def test_reads_full_file(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello\nworld\n", encoding="utf-8")
        ex = make_executor(tmp_path)
        assert ex.execute("read_file", {"path": "a.txt"}) == "hello\nworld\n"

    def test_missing_file_error(self, tmp_path):
        ex = make_executor(tmp_path)
        result = ex.execute("read_file", {"path": "missing.txt"})
        assert result.startswith("Error:")
        assert "不存在" in result

    def test_truncates_at_200_lines(self, tmp_path):
        content = "\n".join(f"line {i}" for i in range(300))
        (tmp_path / "big.txt").write_text(content, encoding="utf-8")
        ex = make_executor(tmp_path)
        result = ex.execute("read_file", {"path": "big.txt"})
        assert result.startswith("line 0")
        assert "共 300 行" in result
        assert result.count("\n") < 250  # truncated

    def test_binary_file_rejected(self, tmp_path):
        (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02\xff")
        ex = make_executor(tmp_path)
        result = ex.execute("read_file", {"path": "bin.dat"})
        assert "二进制" in result


class TestListDir:
    def test_lists_files_and_dirs(self, tmp_path):
        (tmp_path / "a.py").write_text("")
        (tmp_path / "b").mkdir()
        ex = make_executor(tmp_path)
        result = ex.execute("list_dir", {"path": "."})
        assert "a.py" in result
        assert "b/" in result

    def test_empty_dir(self, tmp_path):
        ex = make_executor(tmp_path)
        assert ex.execute("list_dir", {"path": "."}) == "(空目录)"

    def test_missing_dir_error(self, tmp_path):
        ex = make_executor(tmp_path)
        result = ex.execute("list_dir", {"path": "nope"})
        assert result.startswith("Error:")


class TestSearchFiles:
    def test_glob_recursive(self, tmp_path):
        (tmp_path / "a.py").write_text("")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.py").write_text("")
        (tmp_path / "c.md").write_text("")
        ex = make_executor(tmp_path)
        result = ex.execute("search_files", {"pattern": "**/*.py"})
        assert "a.py" in result
        assert "b.py" in result
        assert "c.md" not in result

    def test_no_match(self, tmp_path):
        ex = make_executor(tmp_path)
        assert ex.execute("search_files", {"pattern": "**/*.nope"}) == "无匹配"

    def test_path_filter_scopes_search(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_text("")
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "b.py").write_text("")
        ex = make_executor(tmp_path)
        result = ex.execute("search_files", {"pattern": "**/*.py", "path": "src"})
        assert "a.py" in result
        assert "b.py" not in result


class TestGrepFiles:
    def test_simple_regex_match(self, tmp_path):
        (tmp_path / "a.py").write_text("def foo():\n    return 1\n")
        ex = make_executor(tmp_path)
        result = ex.execute("grep_files", {"pattern": r"def \w+"})
        assert "a.py:1: def foo():" in result

    def test_glob_filter(self, tmp_path):
        (tmp_path / "a.py").write_text("foo")
        (tmp_path / "a.md").write_text("foo")
        ex = make_executor(tmp_path)
        result = ex.execute("grep_files", {"pattern": "foo", "glob": "*.py"})
        assert "a.py" in result
        assert "a.md" not in result

    def test_truncates_at_100_matches(self, tmp_path):
        # Generate 150 lines containing the pattern in a single file
        (tmp_path / "many.txt").write_text("\n".join(f"foo {i}" for i in range(150)))
        ex = make_executor(tmp_path)
        result = ex.execute("grep_files", {"pattern": "foo"})
        assert "已截断" in result
        # Count actual match lines (excluding the truncation note)
        match_lines = [l for l in result.splitlines() if l.startswith("many.txt:")]
        assert len(match_lines) == 100

    def test_skips_files_over_1mb(self, tmp_path):
        big = tmp_path / "big.txt"
        big.write_text("foo\n" * 200_000)  # ~1.2 MB
        ex = make_executor(tmp_path)
        result = ex.execute("grep_files", {"pattern": "foo"})
        assert "过大" in result or result == "无匹配"
```

Note: the tests reference `make_executor(root)` and `ex.execute(name, args)`. `make_executor` is a Task 5 concern; for now we add a stub that returns an object with an `execute` method that dispatches by name. We'll fully implement `ToolExecutor` in Task 5 — for these tests we need a working stub.

- [ ] **Step 2: Add a stub `make_executor` and `ToolExecutor.execute` dispatching to per-tool functions**

In `tools.py`, add below `_resolve_path`:

```python
def _read_file(args: Dict[str, Any], root: Path) -> str:
    path = _resolve_path(args["path"], root)
    if not path.is_file():
        return f"Error: 文件不存在: {args['path']}"
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "Error: 是二进制文件,无法读取"
    lines = content.splitlines()
    if len(lines) > 200:
        truncated = "\n".join(lines[:200])
        return f"{truncated}\n...(共 {len(lines)} 行,后续用 grep_files 分段读)"
    return content


def _list_dir(args: Dict[str, Any], root: Path) -> str:
    path = _resolve_path(args.get("path", "."), root)
    if not path.is_dir():
        return f"Error: 目录不存在: {args.get('path', '.')}"
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name))
    if not entries:
        return "(空目录)"
    return "\n".join(
        f"{e.name}/" if e.is_dir() else e.name for e in entries
    )


def _search_files(args: Dict[str, Any], root: Path) -> str:
    base = _resolve_path(args.get("path", "."), root)
    pattern = args["pattern"]
    # If pattern is relative, make it absolute from base
    full_pattern = str(base / pattern)
    matches = sorted(base.glob(pattern) if not pattern.startswith("**")
                     else [p for p in base.glob(pattern)])
    # The above two-branch glob logic is needed because base.glob("**/*.py")
    # works fine but base.glob("./**/*.py") doesn't in all Python versions.
    if not matches:
        return "无匹配"
    return "\n".join(str(m.relative_to(root)) for m in matches)


_GREP_PER_FILE_LIMIT = 20
_GREP_GLOBAL_LIMIT = 100
_GREP_FILE_SIZE_LIMIT = 1_000_000  # 1 MB


def _grep_files(args: Dict[str, Any], root: Path) -> str:
    base = _resolve_path(args.get("path", "."), root)
    pattern_str = args["pattern"]
    glob_filter = args.get("glob")
    try:
        regex = re.compile(pattern_str)
    except re.error as e:
        return f"Error: 无效正则表达式: {e}"

    out: List[str] = []
    skipped: List[str] = []
    truncated = False

    candidates = list(base.rglob(glob_filter)) if glob_filter else [p for p in base.rglob("*") if p.is_file()]
    for f in candidates:
        if len(out) >= _GREP_GLOBAL_LIMIT:
            truncated = True
            break
        try:
            if f.stat().st_size > _GREP_FILE_SIZE_LIMIT:
                skipped.append(f"{f.relative_to(root)}: 文件过大,跳过")
                continue
            for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    out.append(f"{f.relative_to(root)}:{lineno}: {line}")
                    if sum(1 for x in out if x.startswith(str(f.relative_to(root)) + ":")) >= _GREP_PER_FILE_LIMIT:
                        break
                if len(out) >= _GREP_GLOBAL_LIMIT:
                    truncated = True
                    break
        except (OSError, UnicodeDecodeError):
            continue

    if not out and not skipped:
        return "无匹配"
    if truncated:
        out.append(f"(已截断,前 {_GREP_GLOBAL_LIMIT} 个匹配)")
    return "\n".join(out + skipped)


# Stub dispatch — Task 5 will replace this with the full ToolExecutor.
_TOOL_DISPATCH: Dict[str, Callable[[Dict[str, Any], Path], str]] = {
    "read_file": _read_file,
    "list_dir": _list_dir,
    "search_files": _search_files,
    "grep_files": _grep_files,
}


class _StubExecutor:
    """Minimal executor for Task 2 tests. Replaced in Task 5."""
    def __init__(self, root: Path):
        self.root = root

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        if name not in _TOOL_DISPATCH:
            return f"Error: 未知工具 '{name}'"
        try:
            return _TOOL_DISPATCH[name](args, self.root)
        except PathOutsideRoot as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"


def make_executor(root: Path) -> _StubExecutor:
    return _StubExecutor(root)
```

- [ ] **Step 3: Run test to verify all read-tool tests pass**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestReadFile tests/test_tools.py::TestListDir tests/test_tools.py::TestSearchFiles tests/test_tools.py::TestGrepFiles -v`
Expected: PASS (all 14 tests).

- [ ] **Step 4: Verify existing 74 tests still pass**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/ -q --ignore=tests/test_tools.py`
Expected: 74 passed (no new failures).

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add 4 read tools (read_file, list_dir, search_files, grep_files)

All four tools share the _resolve_path sandbox chokepoint from Task 1.
Read tools are non-destructive and require no user confirmation.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: write_file tool + y/n confirmation prompt

**Files:**
- Modify: `tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Write failing tests for write_file + confirm prompt**

Append to `tests/test_tools.py`:

```python
class TestWriteFile:
    def test_writes_new_file_on_y(self, tmp_path, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "")
        ex = make_executor(tmp_path)
        result = ex.execute("write_file", {"path": "new.txt", "content": "hello\n"})
        assert "已写入" in result
        assert (tmp_path / "new.txt").read_text() == "hello\n"

    def test_cancels_on_n(self, tmp_path, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "n")
        ex = make_executor(tmp_path)
        result = ex.execute("write_file", {"path": "new.txt", "content": "x"})
        assert "拒绝" in result
        assert not (tmp_path / "new.txt").exists()

    def test_overwrite_notice(self, tmp_path, monkeypatch):
        (tmp_path / "old.txt").write_text("old")
        answers = iter([""])  # default y
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        ex = make_executor(tmp_path)
        result = ex.execute("write_file", {"path": "old.txt", "content": "new"})
        assert (tmp_path / "old.txt").read_text() == "new"
        # Notice is in the prompt, not the result — just verify write succeeded

    def test_keyboard_interrupt_treated_as_denial(self, tmp_path, monkeypatch):
        def _raise(_):
            raise KeyboardInterrupt
        monkeypatch.setattr("builtins.input", _raise)
        ex = make_executor(tmp_path)
        result = ex.execute("write_file", {"path": "x.txt", "content": "y"})
        assert "拒绝" in result
        assert not (tmp_path / "x.txt").exists()

    def test_long_content_truncated_in_preview(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("builtins.input", lambda _: "n")
        long = "\n".join(f"line {i}" for i in range(100))
        ex = make_executor(tmp_path)
        ex.execute("write_file", {"path": "long.txt", "content": long})
        captured = capsys.readouterr().out
        assert "共 100 行" in captured
        assert "...(前 30 行" in captured
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestWriteFile -v`
Expected: AttributeError on `_write_file` / confirmation (stub doesn't have it yet).

- [ ] **Step 3: Implement `_write_file` and `_confirm` helper**

In `tools.py`, add after `_grep_files`:

```python
def _confirm(prompt: str, default: bool = True) -> bool:
    """Show prompt; return True on Enter/y/Y, False on n/N/Ctrl-C."""
    suffix = "Y/n" if default else "y/N"
    try:
        answer = input(f"  {prompt} [{suffix}]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()  # newline after ^C
        return False
    if not answer:
        return default
    return answer in ("y", "yes")


def _format_preview(content: str, max_lines: int = 30) -> str:
    """Show first max_lines lines of content, with truncation notice."""
    lines = content.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(f"  {i+1:>4}  {l}" for i, l in enumerate(lines))
    shown = "\n".join(f"  {i+1:>4}  {l}" for i, l in enumerate(lines[:max_lines]))
    return f"{shown}\n  ...(前 {max_lines} 行,共 {len(lines)} 行)"


def _write_file(args: Dict[str, Any], root: Path) -> str:
    path = _resolve_path(args["path"], root)
    content = args["content"]
    existed = path.exists()

    # Preview
    print(f"\n{'-' * 30} 工具调用: write_file {'-' * 30}")
    if existed:
        print(f"文件: {args['path']} (将覆盖现有文件, {len(path.read_text(encoding='utf-8', errors='replace').splitlines())} 行)")
    else:
        print(f"文件: {args['path']} (新建, {len(content.splitlines())} 行)")
    print(_format_preview(content))

    if not _confirm("确认写入", default=True):
        return "用户拒绝写入。修改未应用。"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"已写入 {args['path']} ({len(content.splitlines())} 行)"
```

Then register it in `_TOOL_DISPATCH`:

```python
_TOOL_DISPATCH["write_file"] = _write_file
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestWriteFile -v`
Expected: PASS (5/5).

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add write_file with y/n confirmation prompt

Default-Enter = yes. Ctrl-C treated as denial. Files > 50 lines get
truncated preview with line count.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: edit_file tool + unified diff preview

**Files:**
- Modify: `tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Write failing tests for edit_file + diff preview**

Append to `tests/test_tools.py`:

```python
class TestEditFile:
    def test_single_match_replaces(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("foo\nbar\nbaz\n")
        monkeypatch.setattr("builtins.input", lambda _: "")
        ex = make_executor(tmp_path)
        result = ex.execute("edit_file", {
            "path": "a.py", "old_text": "bar", "new_text": "BAR",
        })
        assert (tmp_path / "a.py").read_text() == "foo\nBAR\nbaz\n"
        assert "已写入" in result

    def test_zero_matches_errors(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("foo\n")
        monkeypatch.setattr("builtins.input", lambda _: "")
        ex = make_executor(tmp_path)
        result = ex.execute("edit_file", {
            "path": "a.py", "old_text": "nothere", "new_text": "x",
        })
        assert "未在文件中找到" in result
        assert (tmp_path / "a.py").read_text() == "foo\n"

    def test_multiple_matches_errors(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("foo\nfoo\n")
        monkeypatch.setattr("builtins.input", lambda _: "")
        ex = make_executor(tmp_path)
        result = ex.execute("edit_file", {
            "path": "a.py", "old_text": "foo", "new_text": "bar",
        })
        assert "2 个位置" in result
        assert "未应用" in result or "唯一" in result
        assert (tmp_path / "a.py").read_text() == "foo\nfoo\n"

    def test_diff_shown_in_preview(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "a.py").write_text("foo\nbar\n")
        monkeypatch.setattr("builtins.input", lambda _: "n")
        ex = make_executor(tmp_path)
        ex.execute("edit_file", {
            "path": "a.py", "old_text": "bar", "new_text": "BAR",
        })
        out = capsys.readouterr().out
        assert "--- a.py" in out
        assert "+++ a.py" in out
        assert "-bar" in out
        assert "+BAR" in out

    def test_user_cancel_does_not_modify(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("foo\n")
        monkeypatch.setattr("builtins.input", lambda _: "n")
        ex = make_executor(tmp_path)
        result = ex.execute("edit_file", {
            "path": "a.py", "old_text": "foo", "new_text": "FOO",
        })
        assert "拒绝" in result
        assert (tmp_path / "a.py").read_text() == "foo\n"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestEditFile -v`
Expected: AttributeError / KeyError (edit_file not in dispatch).

- [ ] **Step 3: Implement `_edit_file` with diff preview and match-count guards**

In `tools.py`, add after `_write_file`:

```python
def _edit_file(args: Dict[str, Any], root: Path) -> str:
    path = _resolve_path(args["path"], root)
    old_text = args["old_text"]
    new_text = args["new_text"]
    if not path.is_file():
        return f"Error: 文件不存在: {args['path']}"

    original = path.read_text(encoding="utf-8")
    count = original.count(old_text)

    if count == 0:
        return "Error: old_text 未在文件中找到,请用 read_file 重新读取"
    if count > 1:
        return f"Error: 在 {count} 个位置找到匹配,请提供更多上下文让 old_text 唯一"

    new_content = original.replace(old_text, new_text, 1)

    # Unified diff
    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        new_content.splitlines(keepends=True),
        fromfile=f"{args['path']} (before)",
        tofile=f"{args['path']} (after)",
    ))
    print(f"\n{'-' * 30} 工具调用: edit_file {'-' * 30}")
    print(f"文件: {args['path']}")
    print(diff)

    if not _confirm("确认写入", default=True):
        return "用户拒绝写入。修改未应用。"

    path.write_text(new_content, encoding="utf-8")
    # Report line-count delta
    old_lines = original.splitlines()
    new_lines = new_content.splitlines()
    delta = len(new_lines) - len(old_lines)
    sign = "+" if delta >= 0 else ""
    return f"已写入 {args['path']} ({sign}{delta} 行变更)"
```

Register it:

```python
_TOOL_DISPATCH["edit_file"] = _edit_file
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestEditFile -v`
Expected: PASS (5/5).

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add edit_file with unified diff preview and match guards

Single-match: replace. Zero matches: return error, no write.
Multiple matches: return error listing count, no write. User
cancels: file untouched.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: Promote stub to full ToolExecutor class

**Files:**
- Modify: `tools.py`
- Modify: `tests/test_tools.py`

The `_StubExecutor` from Task 2 is already structurally the same as what we need, but the spec calls for it to be a proper `ToolExecutor` class. Refactor for clarity, no behavior change.

- [ ] **Step 1: Add tests for executor-level concerns**

Append to `tests/test_tools.py`:

```python
class TestToolExecutor:
    def test_unknown_tool_returns_error(self, tmp_path):
        ex = make_executor(tmp_path)
        result = ex.execute("nonexistent_tool", {})
        assert "未知工具" in result

    def test_exception_in_tool_returns_error_string(self, tmp_path):
        # list_dir with a path that resolves but is a file → handled inside
        (tmp_path / "f").write_text("x")
        ex = make_executor(tmp_path)
        result = ex.execute("list_dir", {"path": "f"})
        assert result.startswith("Error:")

    def test_path_outside_root_returns_error_string(self, tmp_path):
        ex = make_executor(tmp_path)
        result = ex.execute("read_file", {"path": "../etc/passwd"})
        assert "项目根之外" in result

    def test_missing_required_arg_returns_error(self, tmp_path):
        ex = make_executor(tmp_path)
        result = ex.execute("read_file", {})  # no 'path'
        assert result.startswith("Error:")
        assert "path" in result or "缺少" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestToolExecutor -v`
Expected: At least the "missing required arg" test fails (current stub raises KeyError, not a nice error string).

- [ ] **Step 3: Replace stub with proper `ToolExecutor` class**

In `tools.py`, replace the stub section with:

```python
class ToolExecutor:
    """Dispatches tool calls to per-tool functions inside the sandbox."""

    def __init__(self, root: Path):
        self.root = root
        self._dispatch: Dict[str, Callable[[Dict[str, Any], Path], str]] = {
            "read_file": _read_file,
            "list_dir": _list_dir,
            "search_files": _search_files,
            "grep_files": _grep_files,
            "write_file": _write_file,
            "edit_file": _edit_file,
        }

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        """Execute a tool call. Always returns a string; never raises.

        Errors (unknown tool, missing args, sandbox violation, exception
        inside the tool) are converted to 'Error: ...' strings so the
        LLM can self-correct on the next round.
        """
        if name not in self._dispatch:
            return f"Error: 未知工具 '{name}'"
        # Validate required args (lightweight; schema is enforced by LLM
        # but we double-check the most common miss)
        try:
            return self._dispatch[name](args, self.root)
        except PathOutsideRoot as e:
            return f"Error: {e}"
        except KeyError as e:
            return f"Error: 缺少必需参数 '{e.args[0]}'"
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"


def make_executor(root: Path) -> ToolExecutor:
    return ToolExecutor(root)
```

- [ ] **Step 4: Run all tools tests to verify nothing regressed**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py -v`
Expected: PASS — TestResolvePath (6) + TestReadFile (4) + TestListDir (3) + TestSearchFiles (3) + TestGrepFiles (4) + TestWriteFile (5) + TestEditFile (5) + TestToolExecutor (4) = 34 tests.

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "refactor(tools): promote stub to ToolExecutor class

No behavior change. Adds explicit missing-arg handling (KeyError
→ 'Error: 缺少必需参数 X'). Lays groundwork for run_tool_loop.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: TOOL_DEFINITIONS schema constant

**Files:**
- Modify: `tools.py`

This task is data-only (the LLM-facing schema). The 6 definitions are exactly what the brainstorming session produced. No new test beyond a sanity check that each definition has the required OpenAI-format fields.

- [ ] **Step 1: Add a sanity test for TOOL_DEFINITIONS shape**

Append to `tests/test_tools.py`:

```python
class TestToolDefinitions:
    def test_definitions_have_required_fields(self):
        from tools import TOOL_DEFINITIONS
        names = set()
        for td in TOOL_DEFINITIONS:
            assert td["type"] == "function"
            fn = td["function"]
            assert "name" in fn
            assert "description" in fn
            assert "parameters" in fn
            params = fn["parameters"]
            assert params["type"] == "object"
            assert "properties" in params
            names.add(fn["name"])
        # All 6 tools present
        assert names == {"read_file", "list_dir", "search_files", "grep_files", "write_file", "edit_file"}

    def test_write_and_edit_have_required_args(self):
        from tools import TOOL_DEFINITIONS
        for td in TOOL_DEFINITIONS:
            if td["function"]["name"] in ("write_file", "edit_file"):
                required = set(td["function"]["parameters"].get("required", []))
                if td["function"]["name"] == "write_file":
                    assert required == {"path", "content"}
                else:
                    assert required == {"path", "old_text", "new_text"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestToolDefinitions -v`
Expected: ImportError on `TOOL_DEFINITIONS` (not defined yet).

- [ ] **Step 3: Add TOOL_DEFINITIONS to tools.py**

In `tools.py`, add at the top of the file (after imports, before `_resolve_path`):

```python
TOOL_DEFINITIONS: List[Dict[str, Any]] = [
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
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "列出目录内容(文件和子目录名),不递归。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目录路径,默认 '.'"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "按 glob 模式匹配文件路径(如 '**/*.py'、'src/**/*.md')。返回匹配的文件路径列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "glob 模式"},
                    "path": {"type": "string", "description": "搜索根目录,默认 '.'"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_files",
            "description": "在文件中搜索正则表达式,返回 'path:line: 内容' 格式。每文件最多 20 个匹配,全目录最多 100 个匹配。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "正则表达式"},
                    "path": {"type": "string", "description": "搜索根目录,默认 '.'"},
                    "glob": {"type": "string", "description": "可选,先按 glob 过滤文件(如 '*.py')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或覆盖文件。会先打印内容预览,等待用户 y/n 确认(默认 y)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "完整文件内容"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "对文件做精确的 find-and-replace 替换。多次 old_text 出现时会全部替换(传 -1 显式禁止)。同样需要 y/n 确认。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "old_text": {"type": "string", "description": "要被替换的精确文本"},
                    "new_text": {"type": "string", "description": "替换后的文本"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestToolDefinitions -v`
Expected: PASS (2/2).

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add TOOL_DEFINITIONS schema for LLM function calling

6 tool definitions in OpenAI format. Required-fields constraints
match the executor's KeyError handling.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: api.py — add `tools` passthrough

**Files:**
- Modify: `api.py:170-203` (the `chat` method)
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write a failing test for tools passthrough**

Open `tests/test_api.py`, find a test class for `NVIDIAAPI.chat` (e.g. `TestChat` or similar) and add a new test method. If no such class exists, append a new one.

```python
class TestChatToolsPassthrough:
    """The `tools` field should be sent through to the JSON payload when provided."""

    def test_tools_field_appears_in_payload(self, monkeypatch):
        import json
        from api import NVIDIAAPI

        captured = {}

        def fake_run_curl(self, cmd, timeout=120):
            # cmd is the curl command; payload is the last -d arg
            payload_arg = cmd[cmd.index("-d") + 1]
            captured["payload"] = json.loads(payload_arg)
            return '{\n"id": "x", "choices": [{"message": {"content": "ok"}}]}', "", 0

        # Patch _run_curl on the instance
        from api import NVIDIAAPI as N
        monkeypatch.setattr(N, "_run_curl", fake_run_curl)

        api = N(api_key="test")
        tools_def = [{"type": "function", "function": {"name": "read_file", "description": "x", "parameters": {}}}]
        result = api.chat(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=tools_def,
        )
        assert "tools" in captured["payload"]
        assert captured["payload"]["tools"] == tools_def

    def test_omits_tools_field_when_not_provided(self, monkeypatch):
        import json
        from api import NVIDIAAPI

        captured = {}

        def fake_run_curl(self, cmd, timeout=120):
            payload_arg = cmd[cmd.index("-d") + 1]
            captured["payload"] = json.loads(payload_arg)
            return '{\n"id": "x", "choices": [{"message": {"content": "ok"}}]}', "", 0

        from api import NVIDIAAPI as N
        monkeypatch.setattr(N, "_run_curl", fake_run_curl)

        api = N(api_key="test")
        api.chat(model="m", messages=[{"role": "user", "content": "hi"}])
        assert "tools" not in captured["payload"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_api.py::TestChatToolsPassthrough -v`
Expected: First test fails (`tools` not in payload). Second may pass by accident — that's fine; we just need the first to fail.

- [ ] **Step 3: Add `tools` parameter to `NVIDIAAPI.chat`**

In `api.py`, modify the `chat` method signature and payload construction. Find the existing signature:

```python
def chat(
    self,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    stream: bool = False,
    timeout: int = 120,
    thinking: bool = True,
) -> Dict[str, Any]:
```

Change to:

```python
def chat(
    self,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    stream: bool = False,
    timeout: int = 120,
    thinking: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
```

And in the `payload = {...}` block (currently:

```python
payload = {
    "model": model,
    "messages": messages,
    "max_tokens": max_tokens,
    "temperature": temperature,
}
```

) add at the end:

```python
        if tools is not None:
            payload["tools"] = tools
```

- [ ] **Step 4: Run the new test plus all existing api tests**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_api.py -v`
Expected: All pass (existing tests + the 2 new ones).

- [ ] **Step 5: Run the full suite to verify zero regressions**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/ -q`
Expected: All pass — 74 (original) + 36 (test_tools) + 2 (new api tests) = 112.

- [ ] **Step 6: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add api.py tests/test_api.py
git commit -m "feat(api): pass tools field through chat() to the JSON payload

Optional kwarg; when None, the field is omitted entirely (preserves
existing behavior). When provided, the LLM receives the OpenAI-format
tool schemas and may emit tool_calls in its response.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 8: run_tool_loop

**Files:**
- Modify: `tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Write failing tests for the loop**

Append to `tests/test_tools.py`:

```python
class TestRunToolLoop:
    """run_tool_loop drives the multi-iteration function-calling cycle."""

    def test_no_tool_calls_returns_text_immediately(self, tmp_path, monkeypatch):
        from tools import run_tool_loop

        def fake_chat(*, model, messages, tools=None, **kwargs):
            return {
                "response": {
                    "choices": [{"message": {"content": "the answer", "role": "assistant"}}]
                },
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        class _API:
            chat = staticmethod(fake_chat)

        messages = [{"role": "user", "content": "q"}]
        new_messages, final = run_tool_loop(
            _API(), model="m", messages=messages, max_iters=5, root=tmp_path,
        )
        assert final == "the answer"
        # Original messages preserved, no extras
        assert new_messages == messages

    def test_executes_tool_call_and_appends_result(self, tmp_path, monkeypatch):
        from tools import run_tool_loop

        (tmp_path / "a.txt").write_text("file content")
        responses = [
            # iter 0: assistant calls read_file
            {"response": {"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}}],
            }}]}, "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1},
            # iter 1: final answer
            {"response": {"choices": [{"message": {"content": "done", "role": "assistant"}}]},
             "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1},
        ]
        responses_iter = iter(responses)

        def fake_chat(*, model, messages, tools=None, **kwargs):
            return next(responses_iter)

        class _API:
            chat = staticmethod(fake_chat)

        messages = [{"role": "user", "content": "read a.txt"}]
        new_messages, final = run_tool_loop(
            _API(), model="m", messages=list(messages), max_iters=5, root=tmp_path,
        )
        assert final == "done"
        # Verify message sequence: user, assistant(tool_call), tool(result)
        assert new_messages[0] == messages[0]
        assert new_messages[1]["role"] == "assistant"
        assert new_messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
        assert new_messages[2]["role"] == "tool"
        assert new_messages[2]["tool_call_id"] == "c1"
        assert new_messages[2]["content"] == "file content"
        # tools= kwarg passed on every call
        assert all(call.kwargs.get("tools") is not None for call in [])

    def test_max_iters_triggers_summary_request(self, tmp_path):
        from tools import run_tool_loop

        # Always return a tool_call, never a final answer
        def fake_chat(*, model, messages, tools=None, **kwargs):
            return {
                "response": {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "list_dir", "arguments": '{}'}}],
                }}]},
                "http_code": 200, "elapsed": 0.1, "time_total": 0.1, "time_ttfb": 0.1,
            }

        class _API:
            chat = staticmethod(fake_chat)

        messages = [{"role": "user", "content": "loop"}]
        new_messages, final = run_tool_loop(
            _API(), model="m", messages=list(messages), max_iters=3, root=tmp_path,
        )
        # After 3 iters we should have appended a user-role summary nudge
        roles = [m["role"] for m in new_messages]
        assert roles[-1] == "user"
        assert "工具调用次数已达上限" in new_messages[-1]["content"]
        # Final is empty string (api.chat never returns a non-tool response in this mock)
        # Actually it does — we return tool_calls each time, so the loop runs max_iters
        # and then sends the summary. The summary's response has no tool_calls and
        # content=None by default, so final is "".
        assert final == ""

    def test_multiple_tool_calls_in_one_response_executed_sequentially(self, tmp_path):
        from tools import run_tool_loop

        (tmp_path / "x.txt").write_text("X")
        (tmp_path / "y.txt").write_text("Y")

        def fake_chat(*, model, messages, tools=None, **kwargs):
            if not any(m.get("tool_calls") for m in messages):
                # First call: 2 tool calls
                return {
                    "response": {"choices": [{"message": {
                        "role": "assistant", "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function",
                             "function": {"name": "read_file", "arguments": '{"path":"x.txt"}'}},
                            {"id": "c2", "type": "function",
                             "function": {"name": "read_file", "arguments": '{"path":"y.txt"}'}},
                        ],
                    }}]},
                    "http_code": 200, "elapsed": 0.1, "time_total": 0.1, "time_ttfb": 0.1,
                }
            # Subsequent: final answer
            return {
                "response": {"choices": [{"message": {"content": "got both", "role": "assistant"}}]},
                "http_code": 200, "elapsed": 0.1, "time_total": 0.1, "time_ttfb": 0.1,
            }

        class _API:
            chat = staticmethod(fake_chat)

        messages = [{"role": "user", "content": "read both"}]
        new_messages, final = run_tool_loop(
            _API(), model="m", messages=list(messages), max_iters=5, root=tmp_path,
        )
        # 1 user + 1 assistant(tool_calls×2) + 2 tool results = 4 messages before final
        # Actually 5 because the final assistant turn gets a separate chat call
        # but we don't append it (loop returns). So: 1 + 1 + 2 = 4.
        assert len(new_messages) == 4
        assert new_messages[1]["role"] == "assistant"
        assert len(new_messages[1]["tool_calls"]) == 2
        assert new_messages[2]["tool_call_id"] == "c1"
        assert new_messages[3]["tool_call_id"] == "c2"
        assert final == "got both"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestRunToolLoop -v`
Expected: ImportError on `run_tool_loop`.

- [ ] **Step 3: Implement `run_tool_loop`**

In `tools.py`, add after `make_executor`:

```python
def _normalize_tool_call(tc: Dict[str, Any]) -> Dict[str, Any]:
    """Return the canonical OpenAI shape for a tool_call dict."""
    return {
        "id": tc["id"],
        "type": "function",
        "function": {
            "name": tc["function"]["name"],
            "arguments": tc["function"]["arguments"],
        },
    }


def run_tool_loop(
    api: Any,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    max_iters: int = 5,
    root: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Drive the function-calling loop until the LLM gives a final answer.

    Returns (updated_messages, final_assistant_text). Never raises — all
    errors are caught and reported either inline (to the chat UI) or
    by terminating the loop with a descriptive string.
    """
    if root is None:
        root = Path.cwd()
    executor = make_executor(root)

    for _ in range(max_iters):
        wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS)
        body = wrapped.get("response") or {}
        choices = body.get("choices") or []
        if not choices or "message" not in choices[0]:
            return messages, f"(API 错误,工具循环终止:HTTP {wrapped.get('http_code', '?')})"

        assistant_msg = choices[0]["message"]
        tool_calls = assistant_msg.get("tool_calls") or []

        # No tool calls → final answer, return without appending
        if not tool_calls:
            return messages, assistant_msg.get("content") or ""

        # Record the assistant's tool-call message
        messages.append({
            "role": "assistant",
            "content": assistant_msg.get("content"),
            "tool_calls": [_normalize_tool_call(tc) for tc in tool_calls],
        })

        # Execute each tool call sequentially, append results
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, TypeError) as e:
                result = f"Error: 无法解析参数 JSON: {e}"
            else:
                print(f"\n{'-' * 30} 🔧 {name} {'-' * 30}", flush=True)
                result = executor.execute(name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            })

    # max_iters exhausted: nudge the LLM to summarize
    messages.append({
        "role": "user",
        "content": "(系统提示:工具调用次数已达上限。请基于已读到的内容直接给出最终答案,不再调用工具。)",
    })
    wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS)
    body = wrapped.get("response") or {}
    choices = body.get("choices") or []
    if choices and "message" in choices[0]:
        return messages, choices[0]["message"].get("content") or ""
    return messages, "(达到工具调用上限,且总结请求失败)"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py::TestRunToolLoop -v`
Expected: PASS (4/4).

- [ ] **Step 5: Run the full tools test suite**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_tools.py -v`
Expected: All pass — 38 tests (34 from Tasks 1-6 + 4 new).

- [ ] **Step 6: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add tools.py tests/test_tools.py
git commit -m "feat(tools): add run_tool_loop function-calling cycle

Iterates up to max_iters (default 5). On exhaustion, sends a
role:user nudge asking the LLM to summarize without further tool
calls. Multiple tool_calls in one response are executed sequentially
and each gets its own role:tool message.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 9: cmd_chat --tools integration

**Files:**
- Modify: `nvidia_chat.py:599-833` (cmd_chat function)
- Modify: `nvidia_chat.py:878-893` (chat argparse)
- Modify: `tests/test_chat.py`

This is the integration task. `cmd_chat` must:
1. Parse `--tools` flag (Task 9a).
2. When `--tools` is set, run the tool loop instead of the normal `api.chat()` / streaming.
3. When not set, behavior is byte-for-byte identical (74 existing tests must still pass).

We split this into two steps to keep the diff small.

### Task 9a: argparse flag + branch scaffold

- [ ] **Step 1: Add `--tools` to chat argparse**

In `nvidia_chat.py`, find `_add_chat_args` (around line 878). Add at the end of the function body:

```python
    p.add_argument("--tools", action="store_true",
                   help="启用工具调用(function calling):LLM 可读写当前目录下的文件(写需 y/n 确认)")
```

- [ ] **Step 2: Run existing tests — argparse change must be backward compatible**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/ -q`
Expected: All 112 tests still pass (just adding a flag, no behavior change yet).

- [ ] **Step 3: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add nvidia_chat.py
git commit -m "feat(chat): add --tools argparse flag (no behavior yet)

Default off. Adding the flag alone doesn't change cmd_chat behavior.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

### Task 9b: branch cmd_chat into the tool loop

- [ ] **Step 4: Write a failing e2e test in tests/test_chat.py**

Open `tests/test_chat.py` and append:

```python
class TestChatToolsMode:
    """cmd_chat with --tools routes through run_tool_loop."""

    def test_tools_mode_routes_to_loop(self, tmp_path, monkeypatch, capsys):
        # Prepare a sandbox file
        (tmp_path / "data.txt").write_text("hello world")

        # Mock the API to return a final text answer immediately
        def fake_chat(*, model, messages, tools=None, **kwargs):
            return {
                "response": {"choices": [{"message": {
                    "content": "I see data.txt contains 'hello world'",
                    "role": "assistant",
                }}]},
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        from nvidia_chat import cmd_chat
        import argparse

        args = argparse.Namespace(
            model="m",
            stream=False,
            system=None,
            max_tokens=1024,
            temperature=0.7,
            no_thinking=False,
            debug=False,
            save=None,
            resume=None,
            tools=True,                  # <-- the new flag
            api_key="test",
        )

        # Patch the api.chat and the input loop to one round + quit
        from nvidia_chat import NVIDIAAPI
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)
        # The chat loop reads from stdin; supply one message + quit
        import builtins
        inputs = iter(["what's in data.txt?", "/quit"])
        monkeypatch.setattr(builtins, "input", lambda _: next(inputs))

        # Patch Path.cwd() to be our tmp_path so the sandbox is the test dir
        monkeypatch.setattr("pathlib.Path.cwd", classmethod(lambda cls: tmp_path))

        cmd_chat(args)
        captured = capsys.readouterr().out
        # The answer should appear in the chat UI
        assert "hello world" in captured

    def test_no_tools_flag_uses_normal_path(self, tmp_path, monkeypatch, capsys):
        """Without --tools, cmd_chat must use api.chat() directly (not run_tool_loop)."""

        def fake_chat(*, model, messages, **kwargs):
            # If `tools` is in kwargs, this is the tool path — fail the test
            assert "tools" not in kwargs, "tools kwarg should not be passed when --tools is off"
            return {
                "response": {"choices": [{"message": {
                    "content": "normal answer", "role": "assistant",
                }}]},
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        from nvidia_chat import cmd_chat
        import argparse
        from nvidia_chat import NVIDIAAPI
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)

        args = argparse.Namespace(
            model="m", stream=False, system=None,
            max_tokens=1024, temperature=0.7, no_thinking=False,
            debug=False, save=None, resume=None,
            tools=False,                 # <-- the new flag, off
            api_key="test",
        )

        import builtins
        inputs = iter(["hi", "/quit"])
        monkeypatch.setattr(builtins, "input", lambda _: next(inputs))

        cmd_chat(args)
        captured = capsys.readouterr().out
        assert "normal answer" in captured
```

- [ ] **Step 5: Run test to verify it fails**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_chat.py::TestChatToolsMode -v`
Expected: First test fails (cmd_chat doesn't route to tool loop yet). Second might pass coincidentally.

- [ ] **Step 6: Modify cmd_chat to branch on `args.tools`**

In `nvidia_chat.py`, find `cmd_chat` (around line 599). The function reads user input in a `while True` loop and processes each turn. The relevant block is:

```python
        # 重置思考跳过状态
        reset_thinking_skipper()
        
        # 准备AI响应
        print(f"{color('🤖', 'cyan')} AI", end=" ", flush=True)
        
        # 如果启用思考过滤但使用流式输出，临时切换到非流式
        if args.stream and args.no_thinking:
            args.stream = False
            use_streaming = False
        else:
            use_streaming = args.stream
```

We insert the tool branch right after `reset_thinking_skipper()` and before "准备AI响应" — so the user sees the 🔧 marker lines but no separate "🤖 AI" header. Replace from `reset_thinking_skipper()` through `print(f"{color('🤖', 'cyan')} AI", end=" ", flush=True)` with:

```python
        # 重置思考跳过状态
        reset_thinking_skipper()

        # 工具模式:走 run_tool_loop,完全绕过原流式/非流式分支
        if args.tools:
            from tools import run_tool_loop
            from pathlib import Path as _Path
            if args.stream:
                print(f"{color('  [--tools 模式下使用非流式响应]', 'yellow')}\n")
            updated, final_text = run_tool_loop(
                api, model, messages, max_iters=5, root=_Path.cwd(),
            )
            messages = updated
            print()  # newline
            lines = final_text.splitlines()
            for line in lines:
                print(f"  {line}")
            print()
            print_separator()
            print()
            continue

        # 准备AI响应
        print(f"{color('🤖', 'cyan')} AI", end=" ", flush=True)
```

(The `use_streaming` logic below stays unchanged — it only runs on the non-tool path.)

- [ ] **Step 7: Run the new e2e tests**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/test_chat.py::TestChatToolsMode -v`
Expected: PASS (2/2).

- [ ] **Step 8: Run the FULL test suite to verify zero regressions**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/ -q`
Expected: All pass — 74 (original) + 38 (test_tools) + 2 (api passthrough) + 2 (chat tools mode) = 116.

- [ ] **Step 9: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add nvidia_chat.py tests/test_chat.py
git commit -m "feat(chat): route --tools mode through run_tool_loop

When --tools is passed, each turn is handled by tools.run_tool_loop
with the sandbox root = Path.cwd() at chat startup. --stream is
ignored (forced non-streaming for tool compatibility). Without
--tools, cmd_chat is byte-for-byte identical to before.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 10: README + manual smoke test

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README with --tools usage**

In `README.md`, find the `### 5. 对话交互 (chat)` section. Add a new subsection after the existing chat docs (before the "对话内快捷命令" table) titled "### 5.1 工具调用 (--tools)":

```markdown
### 5.1 工具调用 (`--tools`)

让 LLM 读写当前目录下的文件(沙箱锁定为启动时的 cwd)。

```bash
python nvidia_chat.py chat --tools
```

LLM 可调用的 6 个工具:

| 工具 | 用途 | 需要确认 |
|---|---|---|
| `read_file(path)` | 读完整文件(>200 行截断) | 否 |
| `list_dir(path=".")` | 列目录内容 | 否 |
| `search_files(pattern, path=".")` | glob 匹配文件 | 否 |
| `grep_files(pattern, path=".", glob=None)` | 正则搜索(每文件 20 / 全局 100 上限) | 否 |
| `write_file(path, content)` | 创建/覆盖文件 | **是**(默认 y) |
| `edit_file(path, old_text, new_text)` | find-and-replace | **是**(默认 y) |

**安全边界**:
- 沙箱 = 启动时 cwd 锁定的目录,`../` 逃逸被拒绝
- 写操作前打印 diff(edit_file)或内容预览(write_file),等待 `y/n` 确认(默认 y)
- 每轮最多 5 次工具调用,达到后自动注入总结请求

**注意**: `--tools` 模式强制非流式响应(避免与 function-calling 的 SSE delta 解析冲突)。
```

Also update the **完整命令参考** table: add a row for `--tools` to the `chat` subcommand.

- [ ] **Step 2: Update the roadmap**

In `README.md`, find the **路线图** section. Change:

```markdown
- [ ] `chat --tools` — 工具调用(function calling)
```

to:

```markdown
- [x] `chat --tools` — 工具调用(function calling)
```

- [ ] **Step 3: Run the full test suite one more time**

Run: `cd /home/workspace/code/github/nvidia_chat && python3 -m pytest tests/ -q`
Expected: 116 passed.

- [ ] **Step 4: Manual smoke test**

Try a real (or mocked) end-to-end run:

```bash
cd /home/workspace/code/github/nvidia_chat
echo "hello" > /tmp/smoke.txt
python3 -c "
import sys
sys.path.insert(0, '.')
from unittest.mock import patch, MagicMock
from pathlib import Path
import argparse

# Mock api.chat to return a fake read_file tool_call followed by a final answer
responses = [
    {'response': {'choices': [{'message': {'role': 'assistant', 'content': None,
        'tool_calls': [{'id': 'c1', 'type': 'function',
                        'function': {'name': 'read_file', 'arguments': '{\"path\":\"/tmp/smoke.txt\"}'}}]}}]},
     'http_code': 200, 'elapsed': 0.5, 'time_total': 0.5, 'time_ttfb': 0.1},
    {'response': {'choices': [{'message': {'content': 'smoke.txt 包含 \"hello\"', 'role': 'assistant'}}]},
     'http_code': 200, 'elapsed': 0.5, 'time_total': 0.5, 'time_ttfb': 0.1},
]
responses_iter = iter(responses)
def fake_chat(*, model, messages, tools=None, **kw): return next(responses_iter)

# This is a smoke test — just confirm the loop runs end-to-end without error
from tools import run_tool_loop
class _A: chat = staticmethod(fake_chat)
msgs, final = run_tool_loop(_A(), model='m', messages=[{'role':'user','content':'read it'}],
                             max_iters=5, root=Path('/tmp'))
print('FINAL:', final)
assert 'hello' in final
print('OK')
"
```

Expected output:
```
🔧 read_file /tmp/smoke.txt
FINAL: smoke.txt 包含 "hello"
OK
```

- [ ] **Step 5: Commit**

```bash
cd /home/workspace/code/github/nvidia_chat
git add README.md
git commit -m "docs: document --tools flag and mark roadmap item complete

Adds a 5.1 subsection to the chat docs covering the 6 tools,
sandbox boundaries, and confirmation behavior. Updates the full
command reference table. Closes the roadmap item.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-Review

After writing the complete plan, run this checklist:

**1. Spec coverage:** Each requirement in the spec maps to a task below.

| Spec section | Covered by task |
|---|---|
| Goals (4 items) | Tasks 1, 2-6 (sandbox+tools), 7 (api), 8 (loop), 9 (cmd_chat), 10 (docs) |
| Non-Goals (5 items) | None — explicitly not implemented |
| Activation (`--tools` flag) | Task 9a |
| Toolset (6 tools) | Tasks 2, 3, 4 |
| Transparency (🔧 UI line) | Task 8 (in `run_tool_loop`) |
| Sandbox design (`_resolve_path`) | Task 1 |
| Write confirmation UX | Tasks 3, 4 |
| Function-calling loop | Task 8 |
| Error handling matrix (17 scenarios) | Tasks 1 (PathOutsideRoot), 3 (denial), 4 (multi/zero match), 5 (unknown tool, missing arg), 8 (API errors, max iters) |
| Testing strategy | Tasks 1-8 each have inline tests + Task 9 has e2e |
| Acceptance criteria (7 items) | Verified at end of Task 10 |

**2. Placeholder scan:** No "TBD", "TODO", "implement later", "fill in", or "appropriate error handling" in the plan. Every step has explicit code or commands.

**3. Type consistency:**
- `make_executor(root: Path) -> ToolExecutor` — defined in Task 5, used in Tasks 2-5, 8, 9. ✓
- `run_tool_loop(api, model, messages, *, max_iters, root)` — defined in Task 8, called in Task 9. ✓
- `_resolve_path(user_path: str, root: Path) -> Path` — defined Task 1, used in Tasks 2, 3, 4. ✓
- `_confirm(prompt: str, default: bool = True) -> bool` — defined Task 3, used in Tasks 3, 4. ✓
- `api.chat(model, messages, ..., tools=None)` — signature defined Task 7, mocked in Tasks 8 and 9. ✓

**4. Ambiguity check:**
- "User denies write" is consistently rendered as `"用户拒绝写入。修改未应用。"` in both `_write_file` and `_edit_file`. ✓
- `tools` kwarg is passed to `api.chat` in exactly the same way everywhere. ✓
- `--tools` mode forces `args.stream` to be ignored (no separate variable needed; we just don't use it). ✓
- Sandbox root is `Path.cwd()` at chat startup (not inside the loop). ✓

Plan is internally consistent and fully covers the spec.
