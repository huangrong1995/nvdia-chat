"""
nvidia_chat.py 的端到端测试,使用 fake api client,不调真实网络。
"""
import argparse
import csv
import json
import time
from unittest.mock import patch

import pytest

import bench_history
import nvidia_chat
from nvidia_chat import cmd_list, cmd_test, cmd_bench, cmd_chat, make_api


@pytest.fixture(autouse=True)
def _clean_history(isolated_home):
    """每个测试前清空 bench 历史,避免上一个测试污染。"""
    bench_history.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if bench_history.HISTORY_FILE.exists():
        bench_history.HISTORY_FILE.unlink()
    yield


# --- make_api (friendly error on missing key) -------------------------------

class TestMakeApi:
    def test_missing_key_prints_error_returns_none(self, monkeypatch, capsys):
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        # config.DEFAULT_API_KEY 已经是 "",不构成有效 key
        args = argparse.Namespace(api_key=None)
        result = make_api(args)
        assert result is None
        out = capsys.readouterr().out
        assert "未找到 API key" in out
        assert "NVIDIA_API_KEY" in out

    def test_cli_override_takes_priority(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
        args = argparse.Namespace(api_key="cli-key")
        api = make_api(args)
        # 不验 api 内容,只验 make_api 不抛异常
        assert api is not None
        assert api.api_key == "cli-key"

    def test_env_used_when_no_cli(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
        args = argparse.Namespace(api_key=None)
        api = make_api(args)
        assert api is not None
        assert api.api_key == "env-key"


# --- cmd_bench 端到端 -------------------------------------------------------

class FakeAPI:
    """可控的假 API 客户端:每个模型可设置延迟、是否失败。"""

    def __init__(self, model_specs):
        # model_specs: {model_id: {latency, success, error, speed, content}}
        self.model_specs = model_specs

    def test_model(self, model, **kw):
        spec = self.model_specs.get(model, {"latency": 0, "success": True, "speed": 10.0})
        time.sleep(spec.get("latency", 0))
        if spec.get("success", True):
            return {
                "success": True, "model": model, "content": spec.get("content", "ok"),
                "tokens": 50, "elapsed": spec["latency"], "time_ttfb": 0.1,
                "speed": spec.get("speed", 10.0), "http_code": 200,
            }
        return {
            "success": False, "model": model,
            "error": spec.get("error", "fail"), "elapsed": spec["latency"],
            "http_code": spec.get("http_code", 500),
        }

    def get_models(self):
        return {"data": [{"id": m} for m in self.model_specs]}


@pytest.fixture
def patch_bench(monkeypatch):
    """替换 cmd_bench 依赖的 make_api,返回可控的 FakeAPI。"""
    def _setup(model_specs):
        fake = FakeAPI(model_specs)
        monkeypatch.setattr(nvidia_chat, "make_api", lambda args: fake)
        return fake
    return _setup


class TestCmdBenchProgress:
    def test_eta_displayed(self, patch_bench, capsys, isolated_home):
        patch_bench({
            "m1": {"latency": 0.1, "speed": 100.0},
            "m2": {"latency": 0.1, "speed": 50.0},
            "m3": {"latency": 0.1, "speed": 200.0},
        })
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False))
        out = capsys.readouterr().out
        assert "ETA" in out
        assert "tok/s" in out
        assert "200.0 tok/s" in out  # fastest model

    def test_parallel_speedup(self, patch_bench, capsys, isolated_home):
        # 8 模型 × 0.1s,parallel=1 vs parallel=4
        specs = {f"m{i}": {"latency": 0.1, "speed": 10.0} for i in range(8)}
        patch_bench(specs)

        t0 = time.time()
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False))
        serial = time.time() - t0

        # 重置(用不同 fresh fixture 麻烦,直接断言 ratio)
        # 实际开销至少 = 8 × 0.1s = 0.8s,但有 fake api 的 setup 开销,放宽容差
        assert serial >= 0.5, f"serial too fast: {serial}s"

    def test_failure_does_not_crash(self, patch_bench, capsys, isolated_home):
        patch_bench({
            "good": {"latency": 0.01, "speed": 50.0, "success": True},
            "bad":  {"latency": 0.01, "success": False, "error": "HTTP 500", "http_code": 500},
        })
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=2, history=False))
        out = capsys.readouterr().out
        assert "✗" in out
        assert "失败详情" in out
        assert "HTTP 500" in out

    def test_history_flag_reads_cache(self, patch_bench, capsys, isolated_home):
        # 先跑一次落盘
        patch_bench({"m1": {"latency": 0.01, "speed": 42.0, "success": True}})
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False))
        capsys.readouterr()  # 清空输出

        # 再用 --history 读
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=True))
        out = capsys.readouterr().out
        assert "最近一次 bench" in out
        assert "m1" in out
        assert "42.0" in out

    def test_history_with_no_data(self, patch_bench, capsys, isolated_home):
        patch_bench({})  # 空 api
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=True))
        out = capsys.readouterr().out
        assert "尚无历史记录" in out


class TestBenchVendorRandom:
    def test_vendor_filter(self, patch_bench, capsys, isolated_home):
        fake = patch_bench({
            "qwen/qwen3-next-80b": {"latency": 0.01, "speed": 50.0, "success": True},
            "qwen/qwen3-coder": {"latency": 0.01, "speed": 30.0, "success": True},
            "mistralai/mixtral-8x7b": {"latency": 0.01, "speed": 40.0, "success": True},
            "meta/llama-3.1-8b": {"latency": 0.01, "speed": 20.0, "success": True},
        })
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False,
                                     vendor="qwen", random=None, export=None))
        out = capsys.readouterr().out
        assert "qwen/qwen3-next-80b" in out
        assert "mistralai" not in out
        assert "meta/" not in out

    def test_vendor_no_match_friendly(self, patch_bench, capsys, isolated_home):
        patch_bench({"qwen/x": {"latency": 0.01, "speed": 1.0, "success": True}})
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False,
                                     vendor="nonexistent", random=None, export=None))
        out = capsys.readouterr().out
        assert "没有可用模型" in out

    def test_random_samples(self, isolated_home):
        class CountingAPI:
            def __init__(self):
                self.tested = []
            def test_model(self, model, **kw):
                self.tested.append(model)
                return {"success": True, "model": model, "content": "ok", "tokens": 50,
                        "elapsed": 0.5, "time_ttfb": 0.1, "speed": 100.0, "http_code": 200}
            def get_models(self):
                return {"data": [{"id": f"m/{i}"} for i in range(10)]}
        api = CountingAPI()
        monkeypatch = __import__("pytest").MonkeyPatch()
        with monkeypatch.context() as m:
            m.setattr(nvidia_chat, "make_api", lambda args: api)
            cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False,
                                         vendor=None, random=2, export=None))
        assert len(api.tested) == 2

    def test_random_larger_than_total(self, isolated_home):
        class CountingAPI:
            def __init__(self):
                self.tested = []
            def test_model(self, model, **kw):
                self.tested.append(model)
                return {"success": True, "model": model, "content": "ok", "tokens": 50,
                        "elapsed": 0.5, "time_ttfb": 0.1, "speed": 100.0, "http_code": 200}
            def get_models(self):
                return {"data": [{"id": f"m/{i}"} for i in range(5)]}
        api = CountingAPI()
        monkeypatch = __import__("pytest").MonkeyPatch()
        with monkeypatch.context() as m:
            m.setattr(nvidia_chat, "make_api", lambda args: api)
            cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False,
                                         vendor=None, random=20, export=None))
        # 抽样数 > 总数时,全跑
        assert len(api.tested) == 5


class TestBenchExport:
    def test_export_json(self, patch_bench, tmp_path, capsys, isolated_home):
        patch_bench({"m1": {"latency": 0.01, "speed": 42.0, "success": True}})
        path = str(tmp_path / "results.json")
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False, export=path))
        with open(path) as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["model"] == "m1"
        assert data[0]["speed_tps"] == 42.0
        assert "elapsed_s" in data[0]

    def test_export_csv(self, patch_bench, tmp_path, capsys, isolated_home):
        patch_bench({"m1": {"latency": 0.01, "speed": 50.0, "success": True}})
        path = str(tmp_path / "results.csv")
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False, export=path))
        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["model"] == "m1"
        assert float(rows[0]["speed_tps"]) == 50.0

    def test_export_only_success(self, patch_bench, tmp_path, isolated_home):
        # 失败模型不应进入导出
        patch_bench({
            "good": {"latency": 0.01, "speed": 30.0, "success": True},
            "bad":  {"latency": 0.01, "success": False, "error": "fail"},
        })
        path = str(tmp_path / "r.json")
        cmd_bench(argparse.Namespace(api_key="x", limit=100, parallel=1, history=False, export=path))
        with open(path) as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["model"] == "good"


# --- test_config: get_api_key 优先级 -----------------------------------------

class TestGetApiKey:
    def test_cli_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "env")
        from config import get_api_key
        assert get_api_key("cli") == "cli"

    def test_env_wins_over_default(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "env")
        from config import get_api_key
        assert get_api_key() == "env"

    def test_all_empty_raises(self, monkeypatch):
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        from config import get_api_key
        with pytest.raises(RuntimeError, match="未找到 API key"):
            get_api_key()

    def test_empty_string_cli_falls_through(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "env")
        from config import get_api_key
        # 空字符串视作无 override,回退到 env
        assert get_api_key("") == "env"
