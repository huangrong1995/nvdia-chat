"""
思考内容过滤的单元测试。重点:不要误判合法答案。
"""
import pytest

import nvidia_chat
from nvidia_chat import filter_thinking_content, ThinkingSkipper


class TestFilterThinkingContent:
    def test_strict_marker_block_stripped(self):
        # 答案必须 > 10 字符,否则函数兜底会返回原文
        text = (
            "嗯，让我看看\n"
            "这是一个思考过程\n"
            "应该被过滤掉\n"
            "\n"
            "这是真正的答案,包含了所有需要的关键信息。"
        )
        result = filter_thinking_content(text)
        assert "嗯" not in result
        assert "思考过程" not in result
        assert "真正的答案" in result

    def test_ambiguous_marker_kept(self):
        # 这些词常出现在答案本身,不该被过滤
        for text in [
            "好的,我来帮你写一个函数,这是实现代码。",
            "首先,我们需要理解问题,然后才能开始。",
            "然后,我们开始实现整个功能。",
            "接下来是测试,确保代码正常工作。",
            "Okay, let me start with a quick overview.",
            "Let me explain: x = 1, y = 2, then x + y = 3.",
            "I think this is right because the logic is sound.",
        ]:
            result = filter_thinking_content(text)
            assert result == text, f"false positive on {text!r}"

    def test_short_text_falls_back(self):
        # 整段都是"思考"且过滤后 < 10 字符,函数兜底返回原文
        text = "嗯，让我看看这个"  # 9 chars
        result = filter_thinking_content(text)
        assert result == text

    def test_multiline_strict_block(self):
        text = (
            "啊，我想想\n"
            "再多想一会\n"
            "\n"
            "正式答案在这里,所有逻辑都已经验证过了。"
        )
        result = filter_thinking_content(text)
        assert "啊" not in result
        assert "正式答案" in result


class TestThinkingSkipper:
    def test_skips_then_yields(self):
        skipper = ThinkingSkipper()
        chunks = ["嗯，", "让我想想", "\n", "\n", "真正的", "答案", "。"]
        kept = [c for c in chunks if not skipper.should_skip(c)]
        combined = "".join(kept)
        assert "真正的" in combined
        assert "答案" in combined
        assert "嗯" not in combined

    def test_does_not_skip_ambiguous(self):
        skipper = ThinkingSkipper()
        chunks = ["Let me ", "explain", ":", " x=1", "."]
        kept = [c for c in chunks if not skipper.should_skip(c)]
        # "Let me " 不应触发 skip (它不在严格列表中)
        assert "".join(kept) == "".join(chunks)
