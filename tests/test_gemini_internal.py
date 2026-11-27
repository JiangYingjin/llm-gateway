#!/usr/bin/env python3
"""gemini-internal 直连协议的纯函数回归：消息转换、schema 清洗、gzip、签名回放。

用法: python3 tests/test_gemini_internal.py
"""

import base64
import gzip
import json
import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.messages import store_thought_sig_for_gemini  # noqa: E402
from gateway.providers.gemini_internal import (  # noqa: E402
    _convert_messages,
    _convert_tools,
    _encode_body,
)


def test_convert_messages_system_user_assistant_tool():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Beijing\"}"},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather",
         "content": "{\"result\":\"sunny\"}"},
    ]
    contents, system = _convert_messages(messages)

    assert system == "You are helpful."
    assert contents[0] == {"role": "user", "parts": [{"text": "weather?"}]}
    call = contents[1]["parts"][0]["functionCall"]
    assert call["name"] == "get_weather"
    assert call["args"] == {"city": "Beijing"}
    assert call["id"] == "call_1"
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "get_weather"
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {"result": "sunny"}


def test_convert_messages_replays_thought_signature():
    store_thought_sig_for_gemini("sess-sig", "call_sig", b"SIG-abc")
    contents, _ = _convert_messages([{
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call_sig", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"X\"}"}}],
    }], "sess-sig")
    part = contents[0]["parts"][0]
    assert part["thoughtSignature"] == base64.b64encode(b"SIG-abc").decode()
    assert part["functionCall"]["name"] == "get_weather"


def test_convert_messages_honors_client_thought_signature():
    contents, _ = _convert_messages([{
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call_x", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"X\"}"},
                        "thought_signature": "base64:Q0xJRU5U"}],
    }], "sess-sig")
    assert contents[0]["parts"][0]["thoughtSignature"] == "Q0xJRU5U"


def test_convert_messages_inline_image():
    image = base64.b64encode(b"fake-png").decode()
    contents, _ = _convert_messages([{
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        ],
    }])
    parts = contents[0]["parts"]
    assert parts[0] == {"text": "what is this?"}
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert base64.b64decode(parts[1]["inlineData"]["data"]) == b"fake-png"


def test_convert_tools_cleans_unsupported_schema_keys():
    tools = [{"type": "function", "function": {
        "name": "get_weather",
        "description": "weather",
        "parameters": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "$id": "root",
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    }}]
    declarations = _convert_tools(tools)[0]["functionDeclarations"]
    params = declarations[0]["parameters"]
    assert declarations[0]["name"] == "get_weather"
    assert "$schema" not in params and "$id" not in params
    assert "additionalProperties" not in params
    assert params["properties"]["city"] == {"type": "string"}
    assert params["required"] == ["city"]


def test_encode_body_compresses_above_threshold():
    small = {"text": "hi"}
    raw, compressed = _encode_body(small)
    assert compressed is False and json.loads(raw) == small

    large = {"text": "x" * 4096}
    raw, compressed = _encode_body(large)
    assert compressed is True
    assert json.loads(gzip.decompress(raw)) == large


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} passed")


if __name__ == "__main__":
    main()