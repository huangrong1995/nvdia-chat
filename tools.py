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
    try:
        matches = sorted(base.glob(pattern))
    except (ValueError, OSError) as e:
        return f"Error: 无效 glob 模式: {e}"
    # Defense in depth: filter to ensure all matches are within the original
    # sandbox root. The `path` arg is already sandboxed, but the `pattern`
    # can include `..` to escape `base`; this catches that. We resolve()
    # each match first because `is_relative_to` does string-prefix matching
    # and would accept `sub/../outside` as inside `sub` without resolution.
    root_resolved = root.resolve()
    matches = [m for m in matches if m.resolve().is_relative_to(root_resolved)]
    if not matches:
        return "无匹配"
    return "\n".join(str(m.relative_to(root)) for m in matches)


_GREP_GLOBAL_LIMIT = 100
_GREP_FILE_SIZE_LIMIT = 1_000_000  # 1 MB
_GREP_PATTERN_MAX_LEN = 256


def _grep_files(args: Dict[str, Any], root: Path) -> str:
    base = _resolve_path(args.get("path", "."), root)
    pattern_str = args["pattern"]
    if len(pattern_str) > _GREP_PATTERN_MAX_LEN:
        return f"Error: 正则表达式过长(>{_GREP_PATTERN_MAX_LEN} 字符),可能引发性能问题"
    glob_filter = args.get("glob")
    try:
        regex = re.compile(pattern_str)
    except re.error as e:
        return f"Error: 无效正则表达式: {e}"

    out: List[str] = []
    skipped: List[str] = []
    truncated = False

    candidates = list(base.rglob(glob_filter)) if glob_filter else [p for p in base.rglob("*") if p.is_file()]
    # Defense in depth: the `path` arg is sandboxed, but `glob` (and
    # recursively-traversed paths) can include `..` to escape. Filter
    # candidates to those within the original sandbox root. resolve()
    # first because is_relative_to() does string-prefix matching and
    # would accept `sub/../outside` as inside `sub` without resolution.
    root_resolved = root.resolve()
    candidates = [f for f in candidates if f.resolve().is_relative_to(root_resolved)]
    for f in candidates:
        if len(out) >= _GREP_GLOBAL_LIMIT:
            truncated = True
            break
        try:
            if f.stat().st_size > _GREP_FILE_SIZE_LIMIT:
                skipped.append(f"{f.relative_to(root)}: 文件过大,跳过")
                continue
            file_rel = str(f.relative_to(root))
            for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    if len(out) >= _GREP_GLOBAL_LIMIT:
                        truncated = True
                        break
                    out.append(f"{file_rel}:{lineno}: {line}")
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
