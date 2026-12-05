#!/usr/bin/env python3
"""Gemini 协议回归：两种传输共用请求构造，只差 endpoint/envelope/压缩。

用法: python3 tests/test_gemini_internal.py
"""

import base64
import gzip
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import store_thought_sig_for_gemini  # noqa: E402
from gateway.providers.context import ProtocolContext  # noqa: E402
from gateway.providers.gemini import GeminiInternalProtocol, GeminiProtocol  # noqa: E402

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


def _proto(messages, tools=None, session="sess", cls=GeminiInternalProtocol):
    return cls(ProtocolContext(messages=messages, tools=tools or [], session=session))


def test_standard_endpoint_and_key():
    proto = _proto([{"role": "user", "content": "hi"}], cls=GeminiProtocol)
    url, headers = proto._endpoint({"base_url": "https://generativelanguage.googleapis.com"}, "m", "KEY")
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent?alt=sse"
    assert headers == {"x-goog-api-key": "KEY"}
    assert proto._unwrap_chunk() is False


def test_internal_endpoint_and_envelope():
    proto = _proto([{"role": "user", "content": "hi"}])
    url, headers = proto._endpoint({"model_name": "m"}, "m", "unused")
    assert url.endswith("/v1internal:streamGenerateContent?alt=sse")
    assert headers == {}
    assert proto._unwrap_chunk() is True

    payload = proto._wrap_payload(proto._build_payload({"model_name": "m"}), {"model_name": "m"}, "m")
    assert payload["model"] == "m"
    assert payload["project"] == "aicode-consumers"
    assert payload["requestType"] == "agent"
    assert payload["userAgent"] == "antigravity"
    assert payload["requestId"].startswith("agent/")
    assert payload["request"]["contents"][0] == {"role": "user", "parts": [{"text": "hi"}]}
    assert payload["request"]["sessionId"] == "sess"


def test_shared_payload_tools_and_thinking():
    proto = _proto([{"role": "user", "content": "weather?"}], TOOLS)
    payload = proto._build_payload({"reasoning": {"enabled": True}})
    decl = payload["tools"][0]["functionDeclarations"][0]

    assert decl["name"] == "get_weather"
    assert "$schema" not in decl["parameters"]
    assert "additionalProperties" not in decl["parameters"]
    assert payload["toolConfig"] == {"functionCallingConfig": {"mode": "VALIDATED"}}
    assert payload["generationConfig"]["thinkingConfig"] == {"includeThoughts": True}


def test_shared_signature_replay():
    store_thought_sig_for_gemini("sess", "call_1", b"SIG-abc")
    proto = _proto([{
        "role": "assistant", "content": "",
        "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"X\"}"},
        }],
    }])
    contents = proto._build_contents({"model_name": "m"})
    part = contents[0]["parts"][0]

    assert part["thoughtSignature"] == base64.b64encode(b"SIG-abc").decode()
    assert part["functionCall"]["name"] == "get_weather"


def test_internal_wrap_maps_function_role_to_user():
    proto = _proto([{
        "role": "tool", "tool_call_id": "call_1", "name": "get_weather",
        "content": "{\"result\":\"sunny\"}",
    }])
    payload = proto._wrap_payload(proto._build_payload({}), {}, "m")
    assert payload["request"]["contents"][0]["role"] == "user"
    assert payload["request"]["contents"][0]["parts"][0]["functionResponse"]["name"] == "get_weather"


def test_internal_encode_body_gzip_threshold():
    proto = _proto([])
    small, headers = proto._encode_body({"text": "hi"})
    assert headers == {} and json.loads(small) == {"text": "hi"}

    large = {"text": "x" * 4096}
    raw, headers = proto._encode_body(large)
    assert headers == {"Content-Encoding": "gzip"}
    assert json.loads(gzip.decompress(raw)) == large


def test_standard_encode_body_is_plain_json():
    proto = _proto([], cls=GeminiProtocol)
    raw, headers = proto._encode_body({"text": "x" * 4096})
    assert headers == {}
    assert json.loads(raw) == {"text": "x" * 4096}


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} passed")


if __name__ == "__main__":
    main()