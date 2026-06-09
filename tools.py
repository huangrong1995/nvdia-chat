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


# Stub for Task 2; will be replaced with the real executor.
def make_executor(root):
    pass
