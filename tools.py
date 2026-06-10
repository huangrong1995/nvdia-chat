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
            "description": "在文件中搜索正则表达式,返回 'path:line: 内容' 格式。全目录最多 100 个匹配,>1MB 的文件会被跳过。",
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
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Drive the function-calling loop until the LLM gives a final answer.

    Returns (updated_messages, final_assistant_text). Never raises — all
    errors are caught and reported either inline (to the chat UI) or
    by terminating the loop with a descriptive string.
    """
    if root is None:
        root = Path.cwd()
    executor = ToolExecutor(root)

    extra: Dict[str, Any] = {}
    if max_tokens is not None:
        extra["max_tokens"] = max_tokens
    if temperature is not None:
        extra["temperature"] = temperature

    for _ in range(max_iters):
        wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS, **extra)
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
    wrapped = api.chat(model=model, messages=messages, tools=TOOL_DEFINITIONS, **extra)
    body = wrapped.get("response") or {}
    choices = body.get("choices") or []
    if choices and "message" in choices[0]:
        return messages, choices[0]["message"].get("content") or ""
    return messages, "(达到工具调用上限,且总结请求失败)"
