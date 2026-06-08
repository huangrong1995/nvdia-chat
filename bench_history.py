"""
bench 结果持久化与历史加载。

文件位置: ~/.nvidia_chat/bench_history.json
格式:
{
  "version": 1,
  "last_run": "2026-06-05T10:30:00Z",
  "runs": [
    {
      "timestamp": "2026-06-05T10:30:00Z",
      "results": {
        "model-id-1": {"speed": 41.7, "latency": 1.2, "tokens": 50, "elapsed": 1.2},
        ...
      }
    },
    ...
  ]
}
"""
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


HISTORY_DIR = Path.home() / ".nvidia_chat"
HISTORY_FILE = HISTORY_DIR / "bench_history.json"
MAX_RUNS = 30  # 只保留最近 30 次跑,避免无限增长


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_run(results: List[Dict[str, Any]]) -> Path:
    """把一次 bench 的所有结果追加到历史文件。

    参数 results: list of test_model 返回的 dict,只取 success=True 的。
    返回写入的文件路径。
    """
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    # 读取旧历史(如果存在)
    runs: List[Dict[str, Any]] = []
    if HISTORY_FILE.is_file():
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("runs"), list):
                runs = data["runs"]
        except (OSError, json.JSONDecodeError):
            runs = []

    # 把本次结果压成 {model_id: {speed, latency, tokens, elapsed}}
    new_run = {
        "timestamp": _utcnow_iso(),
        "results": {
            r["model"]: {
                "speed": r.get("speed", 0.0),
                "latency": r.get("elapsed", 0.0),
                "tokens": r.get("tokens", 0),
                "elapsed": r.get("elapsed", 0.0),
            }
            for r in results
            if r.get("success")
        },
    }

    runs.append(new_run)
    runs = runs[-MAX_RUNS:]  # 截断

    payload = {
        "version": 1,
        "last_run": new_run["timestamp"],
        "runs": runs,
    }

    # 原子写入:先写临时文件再 rename,避免崩溃时半写
    fd, tmp_path = tempfile.mkstemp(dir=HISTORY_DIR, prefix=".bench_history.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, HISTORY_FILE)
    except Exception:
        # 失败时清理临时文件
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    return HISTORY_FILE


def get_latest() -> Optional[Dict[str, Dict[str, Any]]]:
    """返回最近一次跑的结果 {model_id: {speed, latency, ...}},无历史则 None。"""
    if not HISTORY_FILE.is_file():
        return None
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        runs = data.get("runs", [])
        if not runs:
            return None
        return runs[-1].get("results", {})
    except (OSError, json.JSONDecodeError):
        return None


def get_last_run_time() -> Optional[str]:
    """返回最近一次跑的 ISO8601 时间戳。"""
    if not HISTORY_FILE.is_file():
        return None
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("last_run")
    except (OSError, json.JSONDecodeError):
        return None
