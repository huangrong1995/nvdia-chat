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
