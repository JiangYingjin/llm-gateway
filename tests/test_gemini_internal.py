#!/usr/bin/env python3
"""gemini-internal 传输回归：envelope、tools/thinking、gzip、共享签名回放。

协议语义由 GeminiProtocol 基类承载（与 SDK 传输共用），这里只验证 internal
传输特有的 envelope/压缩，以及跨传输的签名缓存。
用法: python3 tests/test_gemini_internal.py
"""

import base64
import gzip
import json
import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.messages import store_thought_sig_for_gemini  # noqa: E402
from gateway.providers.context import ProtocolContext  # noqa: E402
from gateway.providers.gemini import GeminiInternalProtocol, _dump_content  # noqa: E402

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "weather",
        "parameters": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]


def _proto(messages, tools=None, session="sess"):
    return GeminiInternalProtocol(ProtocolContext(messages=messages, tools=tools or [], session=session))


def test_internal_payload_wraps_envelope():
    proto = _proto([{"role": "user", "content": "hi"}])
    payload = proto._internal_payload({"model_name": "gemini-3-flash"}, "gemini-3-flash")

    assert payload["model"] == "gemini-3-flash"
    assert payload["project"] == "aicode-consumers"
    assert payload["requestType"] == "agent"
    assert payload["userAgent"] == "antigravity"
    assert payload["requestId"].startswith("agent/")
    assert payload["request"]["contents"][0] == {"role": "user", "parts": [{"text": "hi"}]}
    assert payload["request"]["sessionId"] == "sess"


def test_internal_payload_tools_and_thinking():
    proto = _proto([{"role": "user", "content": "weather?"}], TOOLS)
    payload = proto._internal_payload({"model_name": "m", "reasoning": {"enabled": True}}, "m")
    request = payload["request"]

    decl = request["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "get_weather"
    assert "$schema" not in decl["parameters"]
    assert "additionalProperties" not in decl["parameters"]
    assert request["toolConfig"] == {"functionCallingConfig": {"mode": "VALIDATED"}}
    assert request["generationConfig"]["thinkingConfig"] == {"includeThoughts": True}


def test_shared_signature_replay_round_trips():
    store_thought_sig_for_gemini("sess", "call_1", b"SIG-abc")
    proto = _proto([{
        "role": "assistant", "content": "",
        "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"X\"}"},
        }],
    }])
    contents = proto._build_contents({"model_name": "m"})
    part = contents[0].parts[0]

    assert part.thought_signature == b"SIG-abc"
    dumped = _dump_content(contents[0])
    assert dumped["parts"][0]["thoughtSignature"] == base64.b64encode(b"SIG-abc").decode()
    assert dumped["parts"][0]["functionCall"]["name"] == "get_weather"


def test_internal_payload_replays_signature_in_function_call():
    store_thought_sig_for_gemini("sess-sig", "call_2", b"SIG-2")
    proto = _proto([{
        "role": "assistant", "content": "",
        "tool_calls": [{
            "id": "call_2", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"X\"}"},
        }],
    }], session="sess-sig")
    payload = proto._internal_payload({"model_name": "m"}, "m")
    part = payload["request"]["contents"][0]["parts"][0]

    assert part["thoughtSignature"] == base64.b64encode(b"SIG-2").decode()
    assert part["functionCall"]["name"] == "get_weather"


def test_internal_encode_body_gzip_threshold():
    proto = _proto([])
    small, compressed = proto._encode_body({"text": "hi"})
    assert compressed is False and json.loads(small) == {"text": "hi"}

    large = {"text": "x" * 4096}
    raw, compressed = proto._encode_body(large)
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