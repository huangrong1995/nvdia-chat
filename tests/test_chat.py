"""
chat 子命令的端到端测试,包括 --save / --resume / 多行输入。
"""
import argparse
import builtins
import json
import os

import pytest

import nvidia_chat
from nvidia_chat import cmd_chat


class FakeAPI:
    def __init__(self):
        self.chat_calls = []

    def chat(self, *a, **kw):
        self.chat_calls.append(kw.get("messages", a[1] if len(a) > 1 else []))
        return {
            "response": {"choices": [{"message": {"content": "ai reply"}}]},
            "http_code": 200, "elapsed": 0.1, "time_ttfb": 0.01, "time_total": 0.1,
        }

    def get_models(self):
        return {"data": []}


@pytest.fixture
def fake_input(monkeypatch):
    """替换 input() 为可配置序列。每次调用取下一个,耗尽抛 StopIteration。"""
    state = {"values": [], "idx": 0}

    def set_inputs(values):
        state["values"] = list(values)
        state["idx"] = 0

    def _input(prompt=""):
        v = state["values"][state["idx"]]
        state["idx"] += 1
        return v

    monkeypatch.setattr(builtins, "input", _input)
    return set_inputs


@pytest.fixture
def patch_chat(monkeypatch):
    """注入可控的 fake api,返回 (api 实例, args 工厂)。"""
    api_ref = {}

    def _setup():
        api = FakeAPI()
        api_ref["api"] = api
        monkeypatch.setattr(nvidia_chat, "make_api", lambda args: api)
        return api
    return _setup


def _args(**kwargs):
    defaults = {
        "api_key": "x", "model": "m", "stream": False, "system": None,
        "max_tokens": 100, "temperature": 0.7, "no_thinking": False, "debug": False,
        "save": None, "resume": None, "tools": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestChatSave:
    def test_save_on_quit(self, patch_chat, fake_input, tmp_path, capsys):
        api = patch_chat()
        save_path = str(tmp_path / "h.json")
        fake_input(["hi there", "/q"])
        cmd_chat(_args(save=save_path))
        out = capsys.readouterr().out
        assert "对话已保存" in out
        with open(save_path) as f:
            saved = json.load(f)
        assert len(saved) == 2
        assert saved[0]["role"] == "user"
        assert saved[0]["content"] == "hi there"
        assert saved[1]["role"] == "assistant"
        assert saved[1]["content"] == "ai reply"

    def test_save_on_ctrl_c(self, patch_chat, monkeypatch, tmp_path, capsys):
        # 模拟 Ctrl-C 路径也能保存
        api = patch_chat()
        save_path = str(tmp_path / "h.json")
        # 让第一次 input() 抛 KeyboardInterrupt
        import builtins
        def _interrupt(prompt=""):
            raise KeyboardInterrupt
        monkeypatch.setattr(builtins, "input", _interrupt)
        cmd_chat(_args(save=save_path))
        out = capsys.readouterr().out
        assert "对话已保存" in out
        with open(save_path) as f:
            saved = json.load(f)
        # 没有对话内容(空 messages)
        assert isinstance(saved, list)


class TestChatResume:
    def test_resume_loads_history(self, patch_chat, fake_input, tmp_path, capsys):
        history = [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier reply"},
        ]
        path = tmp_path / "h.json"
        path.write_text(json.dumps(history, ensure_ascii=False))

        patch_chat()
        fake_input(["/q"])  # 不发新消息,只是加载然后退出
        cmd_chat(_args(resume=str(path)))
        out = capsys.readouterr().out
        assert "已从" in out and "加载" in out
        assert "2 条消息" in out

    def test_resume_corrupt_file_does_not_crash(self, patch_chat, fake_input, tmp_path, capsys):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        patch_chat()
        fake_input(["/q"])
        cmd_chat(_args(resume=str(bad)))
        out = capsys.readouterr().out
        assert "加载历史失败" in out

    def test_resume_does_not_duplicate_system(self, patch_chat, fake_input, tmp_path, capsys):
        # 已加载的 history 里如果有 system,新加的 --system 不应重复
        history = [
            {"role": "system", "content": "you are X"},
            {"role": "user", "content": "old"},
        ]
        path = tmp_path / "h.json"
        path.write_text(json.dumps(history))
        api = patch_chat()
        fake_input(["new msg", "/q"])
        cmd_chat(_args(resume=str(path), system="you are X"))
        # 验证: 第二次 chat() 调用时,messages 里 system 仍然只有 1 个
        last_messages = api.chat_calls[-1]
        system_msgs = [m for m in last_messages if m["role"] == "system"]
        assert len(system_msgs) == 1


class TestChatMultiline:
    def test_multiline_concatenates(self, patch_chat, fake_input, capsys):
        api = patch_chat()
        fake_input([
            '"""',           # 进入多行
            "def hello():",
            '    print(1)',
            '"""',           # 结束
            "/q",
        ])
        cmd_chat(_args())
        out = capsys.readouterr().out
        assert "多行模式" in out
        # 验证实际发送的内容包含多行
        last_user = [m for m in api.chat_calls[-1] if m["role"] == "user"][-1]
        assert "def hello():" in last_user["content"]
        assert '    print(1)' in last_user["content"]
        assert "\n" in last_user["content"]

    def test_multiline_cancel_on_ctrl_c(self, patch_chat, monkeypatch, capsys):
        # 多行模式下 Ctrl-C 取消,不发任何消息
        import builtins
        calls = [0]
        def _input(prompt=""):
            calls[0] += 1
            if calls[0] == 1:
                return '"""'  # 进入多行
            raise KeyboardInterrupt  # 第二次 Ctrl-C
        monkeypatch.setattr(builtins, "input", _input)
        api = patch_chat()
        cmd_chat(_args())
        out = capsys.readouterr().out
        assert "多行模式" in out
        assert "多行输入已取消" in out
        # 没有 chat 调用
        assert len(api.chat_calls) == 0

    def test_empty_multiline_does_not_send(self, patch_chat, fake_input, capsys):
        api = patch_chat()
        fake_input(['"""', '"""', "/q"])
        cmd_chat(_args())
        out = capsys.readouterr().out
        assert "空内容" in out
        assert len(api.chat_calls) == 0


class TestChatToolsMode:
    """cmd_chat with --tools routes through run_tool_loop."""

    def test_tools_mode_routes_to_loop(self, tmp_path, monkeypatch, capsys):
        # Prepare a sandbox file
        (tmp_path / "data.txt").write_text("hello world")

        # Mock the API to return a final text answer immediately
        def fake_chat(self, *, model, messages, tools=None, **kwargs):
            return {
                "response": {"choices": [{"message": {
                    "content": "I see data.txt contains 'hello world'",
                    "role": "assistant",
                }}]},
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        from nvidia_chat import cmd_chat
        import argparse

        args = argparse.Namespace(
            model="m",
            stream=False,
            system=None,
            max_tokens=1024,
            temperature=0.7,
            no_thinking=False,
            debug=False,
            save=None,
            resume=None,
            tools=True,                  # <-- the new flag
            api_key="test",
        )

        # Patch the api.chat and the input loop to one round + quit
        from nvidia_chat import NVIDIAAPI
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)
        # The chat loop reads from stdin; supply one message + quit
        import builtins
        inputs = iter(["what's in data.txt?", "/quit"])
        monkeypatch.setattr(builtins, "input", lambda _: next(inputs))

        # Patch Path.cwd() to be our tmp_path so the sandbox is the test dir
        monkeypatch.setattr("pathlib.Path.cwd", classmethod(lambda cls: tmp_path))

        cmd_chat(args)
        captured = capsys.readouterr().out
        # The answer should appear in the chat UI
        assert "hello world" in captured

    def test_no_tools_flag_uses_normal_path(self, tmp_path, monkeypatch, capsys):
        """Without --tools, cmd_chat must use api.chat() directly (not run_tool_loop)."""

        def fake_chat(self, *, model, messages, **kwargs):
            # If `tools` is in kwargs, this is the tool path — fail the test
            assert "tools" not in kwargs, "tools kwarg should not be passed when --tools is off"
            return {
                "response": {"choices": [{"message": {
                    "content": "normal answer", "role": "assistant",
                }}]},
                "http_code": 200, "elapsed": 0.5, "time_total": 0.5, "time_ttfb": 0.1,
            }

        from nvidia_chat import cmd_chat
        import argparse
        from nvidia_chat import NVIDIAAPI
        monkeypatch.setattr(NVIDIAAPI, "chat", fake_chat)

        args = argparse.Namespace(
            model="m", stream=False, system=None,
            max_tokens=1024, temperature=0.7, no_thinking=False,
            debug=False, save=None, resume=None,
            tools=False,                 # <-- the new flag, off
            api_key="test",
        )

        import builtins
        inputs = iter(["hi", "/quit"])
        monkeypatch.setattr(builtins, "input", lambda _: next(inputs))

        cmd_chat(args)
        captured = capsys.readouterr().out
        assert "normal answer" in captured
