#!/usr/bin/env python3
"""验证 2026-09-14 修复：developer role 归一化 + 非 function 工具过滤。

背景：Codex CLI 客户端请求带 developer role 消息与 web_search 内置工具，
方舟/opencode 等上游 chat-completions/responses 兼容接口不识别，
导致 dsv4f 叶子 400 并连环 failover（oc→feishu→doubao）。
"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import build_openai_compatible_messages, filter_openai_compatible_tools
from gateway.providers.openai_responses import _tools_to_responses


def test_developer_role_normalized_to_system():
    msgs = [
        {"role": "developer", "content": "你是助手"},
        {"role": "user", "content": "hi"},
    ]
    out = build_openai_compatible_messages(msgs)
    assert out[0]["role"] == "system", out
    assert out[0]["content"] == "你是助手"
    assert out[1]["role"] == "user"


def test_system_role_unchanged():
    msgs = [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "a"}]
    out = build_openai_compatible_messages(msgs)
    assert [m["role"] for m in out] == ["system", "assistant"]


def test_filter_function_tools_only():
    tools = [
        {"type": "function", "function": {"name": "exec_command", "parameters": {}}},
        {"type": "web_search", "external_web_access": True},
        {"type": "function", "function": {"name": "write_stdin"}},
        {"type": "code_interpreter"},
    ]
    out = filter_openai_compatible_tools(tools)
    assert [t["function"]["name"] for t in out] == ["exec_command", "write_stdin"], out


def test_filter_empty_tools():
    assert filter_openai_compatible_tools([]) == []
    assert filter_openai_compatible_tools(None) == []


def test_tools_to_responses_filters_other_by_default():
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
        {"type": "web_search", "external_web_access": True},
    ]
    out = _tools_to_responses(tools)
    assert out == [{"type": "function", "name": "get_weather",
                    "description": "", "parameters": {"type": "object", "properties": {}}}], out


def test_tools_to_responses_keeps_other_when_requested():
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
        {"type": "web_search", "external_web_access": True},
    ]
    out = _tools_to_responses(tools, keep_other=True)
    assert out[0]["type"] == "function" and out[0]["name"] == "get_weather"
    assert out[1] == {"type": "web_search", "external_web_access": True}, out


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
