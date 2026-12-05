#!/usr/bin/env python3
"""验证 `/v1/responses` 对 Responses 上游的原生透传路径。"""

import asyncio
import json
import sys
from unittest import mock

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.adapters import responses as adapter
from gateway.providers.context import ProtocolContext
from gateway.providers.openai_responses import OpenAIResponsesProtocol
from gateway.responses_native import NativeResponsesAccumulator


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


def test_or_dsv4f_responses_uses_chat_compatibility_for_reasoning():
    for model in ("or/dsv4f", "or/dsf"):
        _cc, provider, config, provider_name, _preset = adapter._route_response(
            {"model": model, "input": "请简要思考后回答：2+2 等于几？", "stream": True},
            "Bearer sk-jiangyj",
        )
        assert provider_name == "openai-chat-completions"
        assert config["protocol"] == "openai-chat-completions"
        assert config["_leaf_model"].startswith("or-")
        assert type(provider).__name__ == "OpenAIChatProtocol"


def test_native_responses_applies_model_provider_routing_config():
    # OpenRouter Responses 叶子仍走原生路径；provider 约束不能被 raw 透传丢弃。
    for model in ("or/luna",):
        _cc, provider, config, provider_name, _preset = adapter._route_response(
            {"model": model, "input": "ping", "stream": False},
            "Bearer sk-jiangyj",
        )
        config["extra_body"] = {"provider": {"only": ["primeintellect"]}}
        assert provider_name == "openai-responses"
        assert isinstance(provider, OpenAIResponsesProtocol)

        body = {"model": model, "input": "ping", "provider": {"order": ["other"]}}
        _cfg, payload, _url, _headers, _zstd = provider._prepare_raw_request(
            config, body, stream=False,
        )
        assert payload["provider"] == {"only": ["primeintellect"]}
        assert "extra_body" not in payload


def test_native_responses_accumulator_unifies_stream_facts():
    accumulator = NativeResponsesAccumulator(
        lambda chunk: "upstream-error" if chunk.get("type") == "error" else None,
    )
    accumulator.consume({"type": "response.created", "response": {"id": "resp-1"}})
    accumulator.consume({"type": "response.output_text.delta", "delta": "hello"})
    accumulator.consume({
        "type": "response.output_item.added",
        "item": {"type": "function_call", "id": "call-1", "call_id": "call-1", "name": "lookup"},
    })
    accumulator.consume({"type": "response.function_call_arguments.delta", "delta": '{"q":1}'})
    accumulator.consume({
        "type": "response.incomplete",
        "response": {"id": "resp-1", "status": "incomplete", "output": []},
    })

    result = accumulator.finalize()

    assert result.generation_id == "resp-1"
    assert result.text_parts == ["hello"]
    assert result.tool_calls[0]["function"] == {"name": "lookup", "arguments": '{"q":1}'}
    assert result.response["status"] == "incomplete"
    assert result.response["output"][0]["content"][0]["text"] == "hello"
    assert result.response["output"][1]["arguments"] == '{"q":1}'


def test_native_nonstream_failover_uses_request_executor():
    class _CallProvider(OpenAIResponsesProtocol):
        def __init__(self, name):
            super().__init__(ProtocolContext(messages=[], tools=[]))
            self.name = name
            self.calls = 0

        async def raw_call(self, config, body):
            self.calls += 1
            if self.name == "first":
                return 429, {"content-type": "application/json"}, b'{"error":"busy"}', body, "https://first.invalid/responses"
            return 200, {"content-type": "application/json"}, b'{"id":"native-ok","output":[]}', body, "https://second.invalid/responses"

    async def scenario():
        first = _CallProvider("first")
        second = _CallProvider("second")
        first_cfg = {
            "_leaf_model": "first", "channel": "channel-a", "protocol": "openai-responses",
            "candidates": ["first", "second"], "model_name": "first-model",
        }
        second_cfg = {
            "_leaf_model": "second", "channel": "channel-b", "protocol": "openai-responses",
            "model_name": "second-model",
        }
        original_log = adapter._native_log
        adapter._native_log = lambda **kwargs: None
        try:
            with mock.patch("gateway.request_executor.next_failover", return_value=(second_cfg, "openai-responses")), \
                 mock.patch("gateway.request_executor.up_mark_failure"), \
                 mock.patch("gateway.request_executor.up_mark_success"), \
                 mock.patch("gateway.adapters.responses.resolve_channel", side_effect=lambda cfg: dict(cfg)):
                response = await adapter._native_nonstream(
                    None,
                    {"model": "demo", "input": [], "stream": False},
                    first,
                    first_cfg,
                    "openai-responses",
                    "",
                    create_provider=lambda _protocol, _config: second,
                    affinity_key=lambda: None,
                )
            assert response.status_code == 200
            assert first.calls == 1
            assert second.calls == 1
            assert json.loads(response.body)["id"] == "native-ok"
        finally:
            adapter._native_log = original_log

    asyncio.run(scenario())


def test_native_oauth_nonstream_stream_uses_request_executor():
    class _OAuthStreamProvider(OpenAIResponsesProtocol):
        def __init__(self, name):
            super().__init__(ProtocolContext(messages=[], tools=[]))
            self.name = name
            self.calls = 0

        async def raw_stream(self, config, body):
            self.calls += 1
            if self.name == "first":
                raise RuntimeError("HTTP 429")
            yield {"type": "response.created", "response": {"id": "oauth-resp"}}
            yield {"type": "response.output_text.delta", "delta": "oauth"}
            yield {"type": "response.completed", "response": {
                "id": "oauth-resp", "status": "completed", "output": [],
            }}

    async def scenario():
        first = _OAuthStreamProvider("first")
        second = _OAuthStreamProvider("second")
        first_cfg = {
            "_leaf_model": "first", "channel": "channel-a", "protocol": "openai-responses",
            "candidates": ["first", "second"], "model_name": "first-model",
            "oauth_provider": "openai-codex",
        }
        second_cfg = {
            "_leaf_model": "second", "channel": "channel-b", "protocol": "openai-responses",
            "model_name": "second-model", "oauth_provider": "openai-codex",
        }
        original_log = adapter._native_log
        adapter._native_log = lambda **kwargs: None
        try:
            with mock.patch("gateway.request_executor.next_failover", return_value=(second_cfg, "openai-responses")), \
                 mock.patch("gateway.request_executor.up_mark_failure"), \
                 mock.patch("gateway.request_executor.up_mark_success"), \
                 mock.patch("gateway.adapters.responses.resolve_channel", side_effect=lambda cfg: dict(cfg)):
                response = await adapter._native_nonstream(
                    None,
                    {"model": "demo", "input": [], "stream": False},
                    first,
                    first_cfg,
                    "openai-responses",
                    "",
                    create_provider=lambda _protocol, _config: second,
                    affinity_key=lambda: None,
                )
            assert response.status_code == 200
            assert first.calls == 1
            assert second.calls == 1
            assert json.loads(response.body)["id"] == "oauth-resp"
        finally:
            adapter._native_log = original_log

    asyncio.run(scenario())


def test_native_stream_failover_before_output_uses_request_executor():
    class _StreamProvider(OpenAIResponsesProtocol):
        def __init__(self, name):
            super().__init__(ProtocolContext(messages=[], tools=[]))
            self.name = name
            self.calls = 0

        async def raw_stream(self, config, body):
            self.calls += 1
            if self.name == "first":
                raise RuntimeError("HTTP 429")
            yield {"type": "response.created", "response": {"id": "resp-second"}}
            yield {"type": "response.output_text.delta", "delta": "second"}
            yield {"type": "response.completed", "response": {
                "id": "resp-second", "status": "completed", "output": [],
            }}

    async def scenario():
        first = _StreamProvider("first")
        second = _StreamProvider("second")
        first_cfg = {
            "_leaf_model": "first", "channel": "channel-a", "protocol": "openai-responses",
            "candidates": ["first", "second"], "model_name": "first-model",
        }
        second_cfg = {
            "_leaf_model": "second", "channel": "channel-b", "protocol": "openai-responses",
            "model_name": "second-model",
        }
        original_log = adapter._native_log
        adapter._native_log = lambda **kwargs: None
        try:
            with mock.patch("gateway.request_executor.next_failover", return_value=(second_cfg, "openai-responses")), \
                 mock.patch("gateway.request_executor.up_mark_failure"), \
                 mock.patch("gateway.request_executor.up_mark_success"), \
                 mock.patch("gateway.adapters.responses.resolve_channel", side_effect=lambda cfg: dict(cfg)):
                response = await adapter._native_stream(
                    None,
                    {"model": "demo", "input": [], "stream": True},
                    first,
                    first_cfg,
                    "openai-responses",
                    "",
                    create_provider=lambda _protocol, _config: second,
                    affinity_key=lambda: None,
                )
                chunks = []
                async for chunk in response.body_iterator:
                    chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
            output = "".join(chunks)
            assert first.calls == 1
            assert second.calls == 1
            assert "second" in output
            assert "Responses 上游流式请求失败" not in output
        finally:
            adapter._native_log = original_log

    asyncio.run(scenario())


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
