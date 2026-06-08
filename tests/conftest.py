"""
共享 fixtures。

主要解决两个问题:
  1. 让 `~/.nvidia_chat/` 写入临时目录,避免污染真实 HOME。
  2. 提供一个可控的 fake api 客户端,所有测试都不发真实网络请求。
"""
import os
import sys
import tempfile
import importlib
import pytest

# 把仓库根加进 sys.path,使 `import api` / `import nvidia_chat` 等能找到
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@pytest.fixture
def isolated_home(monkeypatch):
    """把 HOME 指向临时目录,autouse=True 的 fixture 会用它清掉真实 ~/.nvidia_chat。"""
    tmp = tempfile.mkdtemp(prefix="nvidia_chat_test_home_")
    monkeypatch.setenv("HOME", tmp)
    yield tmp
    # 清理:tmp 目录由 tempfile 的 shutil.rmtree 隐式处理(进程退出时)


@pytest.fixture
def reload_modules():
    """返回一个小工具:对传入的模块名强制重新 import(用于测完 config 改 env 后重读 EXCLUDE_PATTERNS 的场景)。"""
    def _reload(*names):
        for name in names:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
        return [sys.modules[n] for n in names if n in sys.modules]
    return _reload
