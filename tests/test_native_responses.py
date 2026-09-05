#!/usr/bin/env python3
"""验证 `/v1/responses` 对 Responses 上游的原生透传路径。"""

import asyncio
import json
import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.adapters import responses as adapter
from gateway.providers.context import ProtocolContext
from gateway.providers.openai_responses import OpenAIResponsesProtocol


class _Request:
    method = "POST"
    headers = {"Authorization": "Bearer sk-jiangyj"}

    def __init__(self, data):
        self._data = data

    async def body(self):
        return json.dumps(self._data).encode()


class _Provider(OpenAIResponsesProtocol):
    def __init__(self):
        super().__init__(ProtocolContext(messages=[], tools=[]))
        self.received = None

    async def raw_stream(self, config, body):
        self.received = body
        yield {"type": "response.created", "response": {"id": "resp_native"}}
        yield {"type": "response.output_text.delta", "delta": "原生"}
        yield {"type": "response.completed", "response": {
            "id": "resp_native", "status": "completed", "output": [],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        }}


def test_raw_payload_preserves_responses_fields():
    proto = OpenAIResponsesProtocol(ProtocolContext(messages=[], tools=[]))
    body = {
        "model": "ds/flash", "input": [{"type": "message"}],
        "include": ["reasoning.encrypted_content"],
        "metadata": {"trace": "native"}, "store": False,
    }
    _cfg, payload, url, _headers, _zstd = proto._prepare_raw_request(
        {"base_url": "https://upstream.invalid", "api_key": "test",
         "model_name": "deepseek-v4-flash", "path": "/responses"},
        body, stream=True)
    assert url == "https://upstream.invalid/responses"
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["stream"] is True
    assert payload["input"] == body["input"]
    assert payload["include"] == body["include"]
    assert payload["metadata"] == body["metadata"]
    assert payload["store"] is False


async def main():
    data = {
        "model": "ds/flash",
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "保留这些字段"},
        ]}],
        "include": ["reasoning.encrypted_content"],
        "metadata": {"trace": "native"},
        "store": False,
        "stream": True,
    }
    provider = _Provider()
    original_route = adapter._route_response
    original_log = adapter._native_log
    adapter._route_response = lambda body, auth: (
        None, provider, {"model_name": "deepseek-v4-flash", "channel": "deepseek",
                         "pricing": None}, "openai-responses", "")
    adapter._native_log = lambda **kwargs: None
    try:
        response = await adapter.openai_responses(_Request(data))
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        output = "".join(chunks)
        assert provider.received == data, provider.received
        assert "event: response.created" in output
        assert '"delta": "原生"' in output
        assert "data: [DONE]" in output
    finally:
        adapter._route_response = original_route
        adapter._native_log = original_log
    print("✅ 原生 Responses 透传单测通过")


if __name__ == "__main__":
    asyncio.run(main())
