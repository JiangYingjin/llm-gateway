#!/usr/bin/env python3
"""验证 2026-09-14 修复：Responses `function_call_output` 的工具结果字段是 `output`。

背景：Codex（wire_api=responses）回传工具结果用
`{"type":"function_call_output","call_id":"...","output":"..."}`，而 `_convert_input`
此前误读 `content`，把工具结果转成空 tool 消息。`/codex/responses` 落到 chat 叶子
（走 `_compat_openai_responses`）时上游模型因此「看不到工具调用结果」。

覆盖：
- `output` 字段被正确读取；
- 兼容旧的 `content` 字段（回退）；
- `output` 为内容块数组时拼接文本；
- function_call → assistant tool_calls 的配对仍正确；
- 转出的消息经 build_responses_input 仍是带真实 output 的 function_call_output。

用法: python3 test_responses_input_convert.py
"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.adapters.responses import (  # noqa: E402
    ResponseConversionError,
    _convert_input,
    _encode_responses_for_chat,
)
from gateway.messages import build_responses_input  # noqa: E402


def test_output_field_preserved():
    items = [
        {"type": "function_call", "call_id": "call_1", "name": "exec_command",
         "arguments": "{\"cmd\":\"ls\"}"},
        {"type": "function_call_output", "call_id": "call_1",
         "output": "真实工具输出：file1\nfile2"},
    ]
    msgs = _convert_input(items)
    tool = [m for m in msgs if m.get("role") == "tool"]
    assert len(tool) == 1, msgs
    assert tool[0]["content"] == "真实工具输出：file1\nfile2", tool[0]
    assert tool[0]["tool_call_id"] == "call_1"


def test_content_field_fallback():
    items = [{"type": "function_call_output", "call_id": "call_2",
              "content": "旧字段回退内容"}]
    msgs = _convert_input(items)
    assert msgs[0]["content"] == "旧字段回退内容", msgs[0]


def test_output_list_joined():
    items = [{"type": "function_call_output", "call_id": "call_3",
              "output": [{"type": "output_text", "text": "第一段"},
                         {"type": "output_text", "text": "第二段"}]}]
    msgs = _convert_input(items)
    assert msgs[0]["content"] == "第一段\n第二段", msgs[0]


def test_output_preferred_over_content():
    items = [{"type": "function_call_output", "call_id": "call_4",
              "output": "新字段", "content": "旧字段"}]
    msgs = _convert_input(items)
    assert msgs[0]["content"] == "新字段", msgs[0]


def test_roundtrip_to_responses_input():
    items = [
        {"type": "function_call", "call_id": "call_5", "name": "exec_command",
         "arguments": "{\"cmd\":\"ls\"}"},
        {"type": "function_call_output", "call_id": "call_5", "output": "输出内容"},
    ]
    msgs = _convert_input(items)
    out_items = build_responses_input(msgs)
    fco = [i for i in out_items if i.get("type") == "function_call_output"]
    assert len(fco) == 1, out_items
    assert fco[0]["output"] == "输出内容", fco[0]
    assert fco[0]["call_id"] == "call_5"


def test_compat_encoder_rejects_unknown_item_instead_of_dropping_it():
    try:
        _encode_responses_for_chat({
            "model": "demo",
            "input": [{"type": "vendor_item", "value": "must-not-disappear"}],
        })
    except ResponseConversionError as exc:
        assert "vendor_item" in str(exc)
    else:
        raise AssertionError("未知 Responses item 不应静默进入 Chat 兼容链路")


def test_compat_encoder_uses_canonical_tool_schema_conversion():
    encoded = _encode_responses_for_chat({
        "model": "demo",
        "tools": [{"type": "function", "name": "weather", "parameters": {}}],
    })
    assert encoded.body["tools"] == [{
        "type": "function", "function": {"name": "weather", "parameters": {}}
    }]


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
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
