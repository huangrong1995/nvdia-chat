"""
compare 子命令的端到端测试。
"""
import argparse
from unittest.mock import patch

import pytest

import nvidia_chat
from nvidia_chat import cmd_compare


class FakeAPI:
    def __init__(self, models=None):
        self.models = models or []
        self.calls = []

    def test_model(self, model, **kw):
        self.calls.append(model)
        return {
            "success": True, "model": model,
            "content": f"reply from {model}",
            "tokens": 50, "elapsed": 1.0, "time_ttfb": 0.1,
            "speed": 100.0, "http_code": 200,
        }

    def get_models(self):
        return {"data": [{"id": m} for m in self.models]}


@pytest.fixture
def patch_compare(monkeypatch):
    """注入 fake api,返回 (api 实例, args 工厂)。"""
    api_ref = {}

    def _setup(models=None):
        api = FakeAPI(models)
        api_ref["api"] = api
        monkeypatch.setattr(nvidia_chat, "make_api", lambda args: api)
        return api

    return _setup


class TestCompare:
    def test_specific_models(self, patch_compare, capsys):
        patch_compare()
        cmd_compare(argparse.Namespace(
            api_key="x", prompt="hi", models="qwen/q,mistralai/m",
            max_tokens=100, temperature=0.7, parallel=2,
        ))
        out = capsys.readouterr().out
        assert "qwen/q" in out
        assert "mistralai/m" in out
        assert "横向对比" in out

    def test_auto_picks_top_3(self, patch_compare, capsys):
        patch_compare(models=["m1", "m2", "m3", "m4", "m5"])
        cmd_compare(argparse.Namespace(
            api_key="x", prompt="hi", models=None,
            max_tokens=100, temperature=0.7, parallel=2,
        ))
        out = capsys.readouterr().out
        assert "m1" in out
        assert "m2" in out
        assert "m3" in out
        # m4, m5 不在 top-3,不应被对比
        assert "▸ m4" not in out
        assert "▸ m5" not in out

    def test_missing_prompt(self, patch_compare, capsys):
        patch_compare()
        cmd_compare(argparse.Namespace(
            api_key="x", prompt=None, models="x/y",
            max_tokens=100, temperature=0.7, parallel=1,
        ))
        out = capsys.readouterr().out
        assert "请提供 prompt" in out

    def test_failure_handled_gracefully(self, monkeypatch, capsys):
        class FlakyAPI:
            def test_model(self, model, **kw):
                if model == "bad":
                    return {"success": False, "model": model, "error": "HTTP 500",
                            "elapsed": 1.0, "http_code": 500}
                return {"success": True, "model": model, "content": "ok",
                        "tokens": 50, "elapsed": 1.0, "time_ttfb": 0.1,
                        "speed": 100.0, "http_code": 200}
            def get_models(self):
                return {"data": []}
        monkeypatch.setattr(nvidia_chat, "make_api", lambda args: FlakyAPI())
        cmd_compare(argparse.Namespace(
            api_key="x", prompt="hi", models="good,bad",
            max_tokens=100, temperature=0.7, parallel=2,
        ))
        out = capsys.readouterr().out
        assert "✗" in out
        assert "HTTP 500" in out
        # good 仍然成功显示
        assert "▸ good" in out
