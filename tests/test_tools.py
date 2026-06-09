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

    def test_absolute_path_outside_root_raises(self, tmp_path):
        # Symmetric to test_dotdot_traversal_raises: LLM might hand back
        # an absolute path it learned from a tool result.
        with pytest.raises(PathOutsideRoot):
            _resolve_path("/etc/passwd", tmp_path)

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

    def test_pattern_with_dotdot_does_not_escape_sandbox(self, tmp_path):
        # The LLM might construct a pattern with `..` to escape the root.
        # The post-filter must catch this.
        sibling = tmp_path.parent / "outside.txt"
        sibling.write_text("should not be reachable")
        try:
            ex = make_executor(tmp_path)
            result = ex.execute("search_files", {"pattern": "../*.txt"})
            assert "outside.txt" not in result
            assert result == "无匹配" or "outside.txt" not in result
        finally:
            sibling.unlink()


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
        # "foo bar baz\n" is 12 bytes; 200_000 reps = 2.4 MB → exceeds the 1MB skip threshold
        big = tmp_path / "big.txt"
        big.write_text("foo bar baz\n" * 200_000)
        ex = make_executor(tmp_path)
        result = ex.execute("grep_files", {"pattern": "foo"})
        assert "过大" in result or result == "无匹配"

    def test_glob_with_dotdot_does_not_escape_sandbox(self, tmp_path):
        # The LLM might construct a glob with `..` to escape the root.
        # The post-filter on candidates must catch this.
        sibling = tmp_path.parent / "outside.txt"
        sibling.write_text("foo")
        try:
            ex = make_executor(tmp_path)
            result = ex.execute("grep_files", {"pattern": "foo", "glob": "../*.txt"})
            assert "outside.txt" not in result
        finally:
            sibling.unlink()

    def test_oversized_regex_rejected(self, tmp_path):
        ex = make_executor(tmp_path)
        long_pattern = "a" * 300
        result = ex.execute("grep_files", {"pattern": long_pattern})
        assert "过长" in result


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
