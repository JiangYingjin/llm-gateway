#!/usr/bin/env python3
"""验证 2026-09-14 修复：chat-completions thinking 模式必须回传 reasoning_content。

DeepSeek thinking 模式下，带 tool_calls 的 assistant 历史必须携带 `reasoning_content`，
否则上游 400 "The `reasoning_content` in the thinking mode must be passed back to the API."
（工具调用循环中上游某轮无思考文本时客户端无从回传）。网关在 thinking 模式为其注入占位
（空格，实测空串仍 400），非 thinking 模式不动。

用法: python3 test_reasoning_content_injection.py
"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import build_openai_compatible_messages  # noqa: E402


def _msgs(*, rc=None, tool_calls=True):
    m = {"role": "assistant", "content": ""}
    if tool_calls:
        m["tool_calls"] = [{"id": "call_a", "type": "function",
                            "function": {"name": "exec_command", "arguments": "{}"}}]
    if rc is not None:
        m["reasoning_content"] = rc
    return [{"role": "user", "content": "hi"}, m]


def test_inject_when_thinking_and_missing():
    out = build_openai_compatible_messages(_msgs(), thinking=True)
    assert out[1].get("reasoning_content") == " ", out[1]


def test_no_inject_when_not_thinking():
    out = build_openai_compatible_messages(_msgs(), thinking=False)
    assert "reasoning_content" not in out[1], out[1]


def test_preserve_real_reasoning():
    out = build_openai_compatible_messages(_msgs(rc="真实思考"), thinking=True)
    assert out[1]["reasoning_content"] == "真实思考", out[1]


def test_non_string_reasoning_replaced_in_thinking():
    m = _msgs(rc={"weird": 1})
    out = build_openai_compatible_messages(m, thinking=True)
    assert out[1]["reasoning_content"] == " ", out[1]


def test_no_tool_calls_no_inject():
    out = build_openai_compatible_messages(_msgs(tool_calls=False), thinking=True)
    assert "reasoning_content" not in out[1], out[1]


def test_reasoning_alias_fallback():
    m = _msgs()
    m[1].pop("reasoning_content", None)
    m[1]["reasoning"] = "别名思考"
    out = build_openai_compatible_messages(m, thinking=True)
    assert out[1]["reasoning_content"] == "别名思考", out[1]


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
