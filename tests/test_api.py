"""
api.py 单元测试。所有 _run_curl 调用都被 monkey-patch 掉,不发真实请求。
"""
import json
import subprocess
import time
from unittest.mock import patch

import pytest

from api import (
    NVIDIAAPI, extract_content, clear_models_cache,
    _MODELS_CACHE_FILE, _MODELS_CACHE_TTL,
)


# --- extract_content ---------------------------------------------------------

class TestExtractContent:
    def test_normal(self):
        assert extract_content({"choices": [{"message": {"content": "hi"}}]}) == "hi"

    def test_none_content(self):
        # 推理/工具调用/拒绝模型 → content 可能是 None
        r = {"choices": [{"message": {"content": None, "role": "assistant"}}]}
        assert extract_content(r) == ""

    def test_missing_content_key(self):
        r = {"choices": [{"message": {"role": "assistant"}}]}
        assert extract_content(r) == ""

    def test_empty_choices(self):
        assert extract_content({"choices": []}) == ""

    def test_no_choices(self):
        # 错误响应没有 choices 键
        assert extract_content({"error": {"message": "x"}}) == ""

    def test_malformed_response(self):
        assert extract_content({}) == ""
        assert extract_content({"choices": "not a list"}) == ""


# --- _run_curl (timeout) -----------------------------------------------------

class TestRunCurlTimeout:
    """TimeoutExpired 必须被兜住,不能向上逃逸。"""

    def test_timeout_returns_sentinel(self):
        api = NVIDIAAPI(api_key="x")
        cmd = ["curl", "-s", "https://example.com"]
        # 直接让 subprocess.run 抛 TimeoutExpired,这是 _run_curl 兜的路径
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd, 3)):
            stdout, stderr, code = api._run_curl(cmd, timeout=3)
        assert code == -1
        assert "timed out" in stderr
        assert stdout == ""


# --- chat 重试逻辑 ------------------------------------------------------------

def _make_stdout(http_code: int) -> str:
    """模拟 curl -w 输出的格式。"""
    return f'{{"ok":true}}\n{http_code}|0.5|0.1'


class TestChatRetry:
    """单层重试循环处理两种瞬时失败(curl 退出码 + HTTP 4xx/5xx)。"""

    def setup_method(self):
        self.api = NVIDIAAPI(api_key="x")
        self.attempts = {"n": 0}

    def _patch(self, responses):
        """responses: list of (stdout, stderr, returncode) tuples, or None for network error.

        patch.object 把 _run_curl 替换为普通函数,Python 仍按描述符协议
        把 self 绑进去,所以签名是 (self, cmd, timeout)。
        """
        def fake(self_, cmd, timeout):
            i = self.attempts["n"]
            self.attempts["n"] += 1
            r = responses[min(i, len(responses) - 1)]
            if r is None:
                return ("", "connection refused", 7)
            return r
        return patch.object(NVIDIAAPI, "_run_curl", new=fake)

    def _msg(self):
        return [{"role": "user", "content": "hi"}]

    def test_503_then_200_retries(self):
        with self._patch([(_make_stdout(503), "", 0), (_make_stdout(200), "", 0)]):
            r = self.api.chat("m", self._msg(), timeout=5)
        assert self.attempts["n"] == 2
        assert r["http_code"] == 200

    def test_200_no_retry(self):
        with self._patch([(_make_stdout(200), "", 0)]):
            r = self.api.chat("m", self._msg(), timeout=5)
        assert self.attempts["n"] == 1
        assert r["http_code"] == 200

    def test_404_no_retry(self):
        # 4xx 业务错误,不重试
        with self._patch([(_make_stdout(404), "", 0)]):
            r = self.api.chat("m", self._msg(), timeout=5)
        assert self.attempts["n"] == 1
        assert r["http_code"] == 404

    def test_persistent_503_gives_up_after_3(self):
        with self._patch([(_make_stdout(503), "", 0)] * 3):
            t0 = time.time()
            r = self.api.chat("m", self._msg(), timeout=5)
            elapsed = time.time() - t0
        assert self.attempts["n"] == 3
        assert r["http_code"] == 503
        # 退避 0.5s + 1.0s = 至少 1.4s
        assert elapsed >= 1.4

    def test_network_error_then_200(self):
        with self._patch([None, (_make_stdout(200), "", 0)]):
            r = self.api.chat("m", self._msg(), timeout=5)
        assert self.attempts["n"] == 2
        assert r["http_code"] == 200

    def test_mixed_503_500_200(self):
        with self._patch([
            (_make_stdout(503), "", 0),
            (_make_stdout(500), "", 0),
            (_make_stdout(200), "", 0),
        ]):
            r = self.api.chat("m", self._msg(), timeout=5)
        assert self.attempts["n"] == 3
        assert r["http_code"] == 200


# --- get_models 缓存 --------------------------------------------------------

class TestGetModelsCache:
    def setup_method(self):
        clear_models_cache()  # 确保无残留

    def teardown_method(self):
        clear_models_cache()

    def _make_fake_api(self):
        """构造一个 _run_curl_with_retry 被 monkey-patch 掉的 api。"""
        api = NVIDIAAPI(api_key="test")
        self.counter = {"n": 0}
        # 描述符协议:patch 后调用仍传 self
        def fake(self_, cmd, timeout=120, max_retries=2):
            self.counter["n"] += 1
            return (json.dumps({"data": [{"id": f"fake-{self.counter['n']}"}]}), "", 0)
        return api, patch.object(NVIDIAAPI, "_run_curl_with_retry", new=fake)

    def test_first_call_fetches(self, isolated_home):
        api, p = self._make_fake_api()
        with p:
            r = api.get_models()
        assert r == {"data": [{"id": "fake-1"}]}
        assert self.counter["n"] == 1

    def test_second_call_hits_cache(self, isolated_home):
        api, p = self._make_fake_api()
        with p:
            r1 = api.get_models()
            r2 = api.get_models()
        assert r1 == r2  # 同一份数据
        assert self.counter["n"] == 1, "second call should NOT have fetched"

    def test_use_cache_false_refetches(self, isolated_home):
        api, p = self._make_fake_api()
        with p:
            api.get_models()
            api.get_models(use_cache=False)
        assert self.counter["n"] == 2

    def test_stale_cache_refetches(self, isolated_home):
        api, p = self._make_fake_api()
        with p:
            api.get_models()  # 1
        # 把缓存时间改成 1 小时前
        payload = json.loads(_MODELS_CACHE_FILE.read_text())
        payload["fetched_at"] = time.time() - 3600
        _MODELS_CACHE_FILE.write_text(json.dumps(payload))
        with p:
            api.get_models()  # 2 (stale → refetch)
        assert self.counter["n"] == 2

    def test_corrupt_cache_ignored(self, isolated_home):
        api, p = self._make_fake_api()
        _MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _MODELS_CACHE_FILE.write_text("not valid json")
        with p:
            api.get_models()
        assert self.counter["n"] == 1, "corrupt cache should be ignored, refetch"

    def test_clear_cache(self, isolated_home):
        api, p = self._make_fake_api()
        with p:
            api.get_models()
        assert _MODELS_CACHE_FILE.is_file()
        assert clear_models_cache() is True
        assert not _MODELS_CACHE_FILE.exists()
        assert clear_models_cache() is False  # 第二次删除返回 False


# --- _chat_stream (timeout) --------------------------------------------------

class TestChatStreamTimeout:
    """流式路径也要有总超时保护。"""

    def test_stream_succeeds(self):
        api = NVIDIAAPI(api_key="x")

        class FakeStdout:
            def __iter__(self): return self
            def __next__(self):
                if not getattr(self, "_sent", False):
                    self._sent = True
                    return 'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                raise StopIteration

        class FakeProc:
            def __init__(self):
                self.stdout = FakeStdout()
                self.stderr = iter([])
            def poll(self): return None
            def kill(self): pass
            def wait(self, timeout=None): return 0

        with patch("subprocess.Popen", return_value=FakeProc()):
            chunks = list(api._chat_stream(
                {"model": "m", "messages": [], "max_tokens": 10, "temperature": 0.7},
                timeout=5,
            ))
        assert chunks == ["hi"]

    def test_stream_timeout(self):
        api = NVIDIAAPI(api_key="x")

        class HangingStdout:
            def __iter__(self): return self
            def __next__(self):
                time.sleep(10)
                return ""

        class HangingProc:
            def __init__(self):
                self.stdout = HangingStdout()
                self.stderr = iter([])
            def poll(self): return None
            def kill(self): pass
            def wait(self, timeout=None): return 0

        with patch("subprocess.Popen", return_value=HangingProc()):
            with pytest.raises(subprocess.TimeoutExpired):
                list(api._chat_stream(
                    {"model": "m", "messages": [], "max_tokens": 10, "temperature": 0.7},
                    timeout=1,
                ))


# --- chat tools passthrough ---------------------------------------------------

class TestChatToolsPassthrough:
    """The `tools` field should be sent through to the JSON payload when provided."""

    def test_tools_field_appears_in_payload(self, monkeypatch):
        import json
        from api import NVIDIAAPI

        captured = {}

        def fake_run_curl(self, cmd, timeout=120):
            # cmd is the curl command; payload is the last -d arg
            payload_arg = cmd[cmd.index("-d") + 1]
            captured["payload"] = json.loads(payload_arg)
            return '{\n"id": "x", "choices": [{"message": {"content": "ok"}}]}', "", 0

        # Patch _run_curl on the instance
        from api import NVIDIAAPI as N
        monkeypatch.setattr(N, "_run_curl", fake_run_curl)

        api = N(api_key="test")
        tools_def = [{"type": "function", "function": {"name": "read_file", "description": "x", "parameters": {}}}]
        result = api.chat(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=tools_def,
        )
        assert "tools" in captured["payload"]
        assert captured["payload"]["tools"] == tools_def

    def test_omits_tools_field_when_not_provided(self, monkeypatch):
        import json
        from api import NVIDIAAPI

        captured = {}

        def fake_run_curl(self, cmd, timeout=120):
            payload_arg = cmd[cmd.index("-d") + 1]
            captured["payload"] = json.loads(payload_arg)
            return '{\n"id": "x", "choices": [{"message": {"content": "ok"}}]}', "", 0

        from api import NVIDIAAPI as N
        monkeypatch.setattr(N, "_run_curl", fake_run_curl)

        api = N(api_key="test")
        api.chat(model="m", messages=[{"role": "user", "content": "hi"}])
        assert "tools" not in captured["payload"]
