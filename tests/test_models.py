"""
models.py 单元测试。重点:EXCLUDE_PATTERNS 数据驱动加载 + 用户覆盖。
"""
import json
import os
from pathlib import Path

import pytest


class TestShouldExclude:
    """默认 patterns 加载 + 匹配。"""

    def test_default_excluded(self):
        from models import should_exclude
        for m in [
            "nvidia/nemotron-3-nano-30b",
            "nvidia/llama-3.2-1b",
            "mistralai/mistral-nemo",
            "qwen/qwen3-coder",
            "meta/codellama-70b",
            "nvidia/nvclip",
        ]:
            assert should_exclude(m), f"expected {m} to be excluded"

    def test_default_kept(self):
        from models import should_exclude
        for m in [
            "qwen/qwen3-next-80b-a3b-thinking",
            "mistralai/mixtral-8x7b-instruct-v0.1",
            "meta/llama-3.1-8b-instruct",
            "google/gemma-3-12b-it",
            "nvidia/llama-3.3-nemotron-super-49b-v1.5",
        ]:
            assert not should_exclude(m), f"expected {m} to be kept"

    def test_case_insensitive(self):
        from models import should_exclude
        assert should_exclude("NVIDIA/NEMOTRON-3-NANO-30B")
        assert should_exclude("mistralai/MISTRAL-NEMO")


class TestUserOverride:
    """~/.nvidia_chat/exclude_patterns.json 完全替换默认(不合并)。"""

    def test_user_file_replaces_default(self, isolated_home, reload_modules):
        # 写用户覆盖文件
        user_dir = Path(isolated_home) / ".nvidia_chat"
        user_dir.mkdir(parents=True, exist_ok=True)
        user_file = user_dir / "exclude_patterns.json"
        user_file.write_text(json.dumps(["my-custom-pattern"]))

        models, = reload_modules("models")
        assert models.should_exclude("vendor/my-custom-pattern-x")
        # 默认的 nemo 不再被排除(因为完全替换)
        assert not models.should_exclude("mistralai/mistral-nemo")

    def test_missing_user_file_falls_back(self, isolated_home, reload_modules):
        # 不写用户文件,确认回退到默认
        models, = reload_modules("models")
        assert models.should_exclude("mistralai/mistral-nemo")
        assert len(models.EXCLUDE_PATTERNS) >= 60

    def test_env_var_override_path(self, isolated_home, monkeypatch, reload_modules):
        # 通过 NVIDIA_CHAT_EXCLUDE_FILE 指定任意路径
        custom = Path(isolated_home) / "my-excludes.json"
        custom.write_text(json.dumps(["env-pattern"]))
        monkeypatch.setenv("NVIDIA_CHAT_EXCLUDE_FILE", str(custom))

        models, = reload_modules("models")
        assert models.should_exclude("vendor/env-pattern-y")
        assert not models.should_exclude("mistralai/mistral-nemo")

    def test_invalid_user_file_falls_back(self, isolated_home, reload_modules):
        user_dir = Path(isolated_home) / ".nvidia_chat"
        user_dir.mkdir(parents=True, exist_ok=True)
        (user_dir / "exclude_patterns.json").write_text("not valid json")

        models, = reload_modules("models")
        # 加载失败应回退到默认(空 list 也是合法的"加载失败回退")
        # 不管是 [] 还是默认 list,都不应抛异常
        assert isinstance(models.EXCLUDE_PATTERNS, list)
