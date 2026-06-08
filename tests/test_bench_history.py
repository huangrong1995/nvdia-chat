"""
bench_history.py 单元测试。
"""
import json
import time
from pathlib import Path

import pytest

import bench_history


@pytest.fixture(autouse=True)
def _isolated(isolated_home):
    """每个测试都跑在临时 HOME 下,不污染真实 ~/.nvidia_chat。"""
    # 清掉上一个测试可能留下的历史(autouse 先于各 test 跑)
    bench_history.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if bench_history.HISTORY_FILE.exists():
        bench_history.HISTORY_FILE.unlink()
    yield


def _fake_result(model, success=True, speed=10.0, elapsed=1.0):
    r = {
        "model": model,
        "success": success,
        "elapsed": elapsed,
        "http_code": 200 if success else 500,
    }
    if success:
        r.update({"content": "ok", "tokens": 50, "speed": speed, "time_ttfb": 0.1})
    else:
        r.update({"error": "HTTP 500"})
    return r


class TestSaveRun:
    def test_creates_file(self):
        path = bench_history.save_run([_fake_result("m1")])
        assert path == bench_history.HISTORY_FILE
        assert path.is_file()

    def test_only_successful_models_saved(self):
        bench_history.save_run([
            _fake_result("good", success=True, speed=20.0),
            _fake_result("bad", success=False),
        ])
        latest = bench_history.get_latest()
        assert "good" in latest
        assert "bad" not in latest
        assert latest["good"]["speed"] == 20.0

    def test_appends_multiple_runs(self):
        bench_history.save_run([_fake_result("m1", speed=10.0)])
        bench_history.save_run([_fake_result("m2", speed=20.0)])
        latest = bench_history.get_latest()
        # 只保留最新一次
        assert "m1" not in latest
        assert "m2" in latest

    def test_truncates_to_max_runs(self):
        for i in range(bench_history.MAX_RUNS + 5):
            bench_history.save_run([_fake_result(f"m{i}")])
        payload = json.loads(bench_history.HISTORY_FILE.read_text())
        assert len(payload["runs"]) == bench_history.MAX_RUNS

    def test_atomic_write_no_partial_file(self):
        # 即使 save_run 成功,也不应留下 .tmp 文件
        bench_history.save_run([_fake_result("m1")])
        tmp_files = list(bench_history.HISTORY_DIR.glob("*.tmp"))
        assert tmp_files == []

    def test_last_run_timestamp_updated(self):
        before = bench_history.get_last_run_time()
        time.sleep(1.1)  # 跨秒
        bench_history.save_run([_fake_result("m1")])
        after = bench_history.get_last_run_time()
        assert before is None or after > before
        assert after is not None


class TestGetLatest:
    def test_no_history_returns_none(self):
        assert bench_history.get_latest() is None
        assert bench_history.get_last_run_time() is None

    def test_returns_dict(self):
        bench_history.save_run([_fake_result("m1", speed=42.0)])
        latest = bench_history.get_latest()
        assert isinstance(latest, dict)
        assert latest["m1"]["speed"] == 42.0
        assert "latency" in latest["m1"]
        assert "tokens" in latest["m1"]


class TestCorruption:
    def test_corrupt_file_returns_none(self):
        bench_history.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        bench_history.HISTORY_FILE.write_text("garbage")
        assert bench_history.get_latest() is None
        assert bench_history.get_last_run_time() is None
