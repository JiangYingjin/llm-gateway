#!/usr/bin/env python3
"""验证 Responses 能力外观（方案 B）与内部能力错误分类（方案 D）。

覆盖真实故障场景：`/v1/responses` 请求从 responses 协议叶子切换到 chat 协议叶子时，
旧实现直接调用 `provider.raw_stream` 抛 AttributeError，被误判为上游 retryable，
给健康叶子写冷却并发「叶子故障自动切换」通知。

断言：
1. 能力外观幂等：已有 raw_* 的 provider 原样返回，只有 generate() 的被包装；
2. raw_stream 合成事件满足 NativeResponsesAccumulator 与 _native_stream_error 契约，
   文本、推理、工具调用、usage 全部落地；
3. raw_call 返回 Responses JSON（含 function_call 输出项）；
4. 上游错误事件映射为 error chunk（执行器可据此分类切换）；
5. is_internal_capability_error 只认网关内部能力缺口，不误伤真实上游错误。

用法: python3 tests/test_responses_over_chat.py
"""

import asyncio
import json
import sys
from unittest import mock

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.adapters import responses as adapter
from gateway.adapters.responses import (
    _native_stream_error,
    _native_stream_has_output,
)
from gateway.events import (
    done_event,
    reasoning_delta,
    text_delta,
    tool_call_delta,
    tool_call_end,
    tool_call_start,
    upstream_error,
    usage_event,
)
from gateway.providers.openai_responses import OpenAIResponsesProtocol
from gateway.providers.context import ProtocolContext
from gateway.providers.responses_facade import (
    ResponsesFacadeError,
    ResponsesOverChatProvider,
    as_responses_provider,
)
from gateway.request_executor import is_internal_capability_error
from gateway.responses_native import NativeResponsesAccumulator


_RESPONSES_BODY = {
    "model": "dsv4f",
    "input": [{"type": "message", "role": "user",
               "content": [{"type": "input_text", "text": "你好"}]}],
    "stream": True,
}


class _ChatOnlyProvider:
    """只有 generate() 的叶子，模拟 OpenAIChatProtocol / GeminiProtocol。"""

    def __init__(self, *, error: str = ""):
        self.error = error
        self.received_config = None

    async def generate(self, config):
        self.received_config = config
        if self.error:
            yield upstream_error(self.error, "before_emit")
            return
        yield reasoning_delta("先想一下。")
        yield text_delta("你好")
        yield text_delta("，世界")
        yield tool_call_start(0, "call_abc", "lookup")
        yield tool_call_delta(0, "call_abc", '{"q":')
        yield tool_call_delta(0, "call_abc", '1}')
        yield tool_call_end(0, "call_abc", "lookup", '{"q":1}')
        yield usage_event({"prompt_tokens": 7, "completion_tokens": 5,
                           "cache_read_tokens": 2})
        yield done_event()


def test_facade_is_idempotent():
    native = OpenAIResponsesProtocol(ProtocolContext(messages=[], tools=[]))
    assert as_responses_provider(native) is native, "已有 raw_* 能力不应被二次包装"

    chat_only = _ChatOnlyProvider()
    wrapped = as_responses_provider(chat_only)
    assert isinstance(wrapped, ResponsesOverChatProvider)
    assert as_responses_provider(wrapped) is wrapped, "包装必须幂等"

    class _Nothing:
        pass

    try:
        as_responses_provider(_Nothing())
    except ResponsesFacadeError:
        pass
    else:  # pragma: no cover - 兜底
        raise AssertionError("既无 raw_* 又无 generate 的 provider 应报 ResponsesFacadeError")
    print("✅ 能力外观幂等与拒绝非法 provider")


def test_raw_stream_satisfies_native_contract():
    async def scenario():
        inner = _ChatOnlyProvider()
        facade = as_responses_provider(inner)
        chunks = [chunk async for chunk in facade.raw_stream({}, _RESPONSES_BODY)]

        # 报文与 chat 叶子收到的是 IR 翻译后的 Chat body（input_text → Chat 文本分片）
        assert inner.received_config["model"] == "dsv4f"
        content = inner.received_config["messages"][0]["content"]
        if isinstance(content, list):
            content = "".join(str(part.get("text") or "") for part in content)
        assert content == "你好", content

        # 合成事件必须满足原生消费契约
        assert chunks[0]["type"] == "response.created"
        assert not any(_native_stream_error(chunk) for chunk in chunks), "不应产生 error 事件"
        assert _native_stream_has_output(chunks[0]), "response.created 起即不可重放"
        assert chunks[-1]["type"] == "response.completed"

        accumulator = NativeResponsesAccumulator(_native_stream_error)
        for chunk in chunks:
            accumulator.consume(chunk)
        result = accumulator.finalize()

        assert result.error == "", result.error
        assert result.text_parts == ["你好", "，世界"], result.text_parts
        assert result.reasoning_parts == ["先想一下。"], result.reasoning_parts
        assert result.tool_calls[0]["function"] == {"name": "lookup", "arguments": '{"q":1}'}
        assert result.response["status"] == "completed"
        assert result.response["usage"]["input_tokens"] == 7
        assert result.response["usage"]["output_tokens"] == 5
        assert result.response["usage"]["input_tokens_details"]["cached_tokens"] == 2
        output_types = [item["type"] for item in result.response["output"]]
        assert output_types == ["message", "reasoning", "function_call"], output_types

    asyncio.run(scenario())
    print("✅ raw_stream 合成事件满足原生契约（文本/推理/工具调用/usage）")


def test_raw_call_returns_responses_json():
    async def scenario():
        inner = _ChatOnlyProvider()
        facade = as_responses_provider(inner)
        status, _headers, content, payload, url = await facade.raw_call(
            {"base_url": "https://chat.invalid/v1"}, dict(_RESPONSES_BODY, stream=False),
        )
        assert status == 200
        assert url == "https://chat.invalid/v1"
        assert payload["model"] == "dsv4f"
        body = json.loads(content)
        assert body["object"] == "response"
        items_by_type = {item["type"]: item for item in body["output"]}
        assert items_by_type["message"]["content"][0]["text"] == "你好，世界"
        assert items_by_type["reasoning"]["summary"][0]["text"] == "先想一下。"
        assert items_by_type["function_call"]["arguments"] == '{"q":1}'
        assert body["usage"]["input_tokens"] == 7

    asyncio.run(scenario())
    print("✅ raw_call 返回完整 Responses JSON")


def test_upstream_error_is_visible_to_executor():
    async def scenario():
        facade = as_responses_provider(_ChatOnlyProvider(error="HTTP 429 限流"))
        chunks = [chunk async for chunk in facade.raw_stream({}, _RESPONSES_BODY)]
        errors = [_native_stream_error(chunk) for chunk in chunks]
        assert any(errors), "上游错误必须映射为可被 _native_stream_error 识别的事件"
        assert chunks[-1]["type"] == "error"

        status, _headers, content, _payload, _url = await facade.raw_call(
            {}, dict(_RESPONSES_BODY, stream=False),
        )
        assert status == 429, status
        assert "429" in json.loads(content)["error"]["message"]

        facade = as_responses_provider(_ChatOnlyProvider(error="上游崩了"))
        status, _headers, content, _payload, _url = await facade.raw_call(
            {}, dict(_RESPONSES_BODY, stream=False),
        )
        assert status == 502, status
        assert json.loads(content)["error"]["message"] == "上游崩了"

    asyncio.run(scenario())
    print("✅ 上游错误保持可分类状态（流式 error 事件 / 非流式 >=400）")


def test_internal_capability_error_classification():
    assert is_internal_capability_error(
        "'OpenAIChatProtocol' object has no attribute 'raw_stream'"
    )
    assert is_internal_capability_error(
        "'GeminiProtocol' object has no attribute 'raw_call'"
    )
    assert is_internal_capability_error("ResponsesFacadeError: 无法驱动")
    for upstream in (
        "Responses 上游 HTTP 500",
        "HTTP 429 rate_limit exceeded",
        "InvalidSubscription: 订阅无效",
        "连接超时",
        "'str' object has no attribute 'strip'",
    ):
        assert not is_internal_capability_error(upstream), upstream
    print("✅ 内部能力错误分类不误伤真实上游错误")


def test_native_stream_failover_to_chat_leaf_recovers():
    """验证现场故障闭环：Responses 首选叶子失败，failover 到 chat 叶子顺利恢复。"""
    class _FailingResponsesProvider(OpenAIResponsesProtocol):
        def __init__(self):
            super().__init__(ProtocolContext(messages=[], tools=[]))
            self.calls = 0

        async def raw_stream(self, config, body):
            self.calls += 1
            if False:
                yield {}
            raise RuntimeError("InvalidSubscription: 订阅无效")

    async def scenario():
        first = _FailingResponsesProvider()
        second = _ChatOnlyProvider()
        first_cfg = {
            "_leaf_model": "ark-doubao/dsv4f", "channel": "doubao-sub",
            "protocol": "openai-responses", "candidates": ["ark-doubao/dsv4f", "ark-feishu/dsv4f"],
            "model_name": "dsv4f",
        }
        second_cfg = {
            "_leaf_model": "ark-feishu/dsv4f", "channel": "feishu-sub",
            "protocol": "openai-chat-completions",
            "model_name": "dsv4f",
        }
        original_log = adapter._native_log
        adapter._native_log = lambda **kwargs: None
        try:
            with mock.patch("gateway.request_executor.next_failover", return_value=(second_cfg, "openai-chat-completions")), \
                 mock.patch("gateway.request_executor.up_mark_failure") as mark_fail, \
                 mock.patch("gateway.request_executor.up_mark_success") as mark_success, \
                 mock.patch("gateway.request_executor.notify_failover") as notify_fo, \
                 mock.patch("gateway.adapters.responses.resolve_channel", side_effect=lambda cfg: dict(cfg)):
                response = await adapter._native_stream(
                    None,
                    dict(_RESPONSES_BODY),
                    first,
                    first_cfg,
                    "openai-responses",
                    "",
                    create_provider=lambda _protocol, _config: second,
                    affinity_key=lambda: None,
                )
                assert response.status_code == 200
                chunks = []
                async for raw in response.body_iterator:
                    line = raw.decode() if isinstance(raw, bytes) else raw
                    chunks.append(line)
                assert any("response.created" in c for c in chunks)
                assert any("response.completed" in c for c in chunks)
                # 首候选被记为真实上游失败
                mark_fail.assert_called_once()
                assert mark_fail.call_args[0][0] == "ark-doubao/dsv4f"
                # 切换通知发生且原因反映真实业务故障
                notify_fo.assert_called_once()
                reason = notify_fo.call_args[0][3]
                assert "InvalidSubscription" in reason
                assert "has no attribute" not in reason
                # 成功在第二候选恢复
                mark_success.assert_called_once_with("ark-feishu/dsv4f")
        finally:
            adapter._native_log = original_log

    asyncio.run(scenario())
    print("✅ 原生流式请求成功跨协议 failover 到 chat 叶子并完成恢复")


def test_internal_capability_error_does_not_mark_channel_failure_or_notify():
    """方案 D：网关内部能力缺失异常只作为 internal failover，不打冷却，不通知。"""
    class _BrokenProvider:
        # 既无 raw_stream，又无 generate
        pass

    class _RecoveredProvider(_ChatOnlyProvider):
        pass

    async def scenario():
        broken = _BrokenProvider()
        recovered = _RecoveredProvider()
        first_cfg = {
            "_leaf_model": "broken-leaf", "channel": "broken-chan",
            "protocol": "unknown", "candidates": ["broken-leaf", "ok-leaf"],
            "model_name": "demo",
        }
        second_cfg = {
            "_leaf_model": "ok-leaf", "channel": "ok-chan",
            "protocol": "openai-chat-completions",
            "model_name": "demo",
        }
        original_log = adapter._native_log
        adapter._native_log = lambda **kwargs: None
        try:
            with mock.patch("gateway.request_executor.next_failover", return_value=(second_cfg, "openai-chat-completions")), \
                 mock.patch("gateway.request_executor.up_mark_failure") as mark_fail, \
                 mock.patch("gateway.request_executor.up_mark_success") as mark_success, \
                 mock.patch("gateway.request_executor.notify_failover") as notify_fo, \
                 mock.patch("gateway.adapters.responses.resolve_channel", side_effect=lambda cfg: dict(cfg)):
                response = await adapter._native_stream(
                    None,
                    dict(_RESPONSES_BODY),
                    broken,
                    first_cfg,
                    "openai-responses",
                    "",
                    create_provider=lambda _protocol, _config: recovered,
                    affinity_key=lambda: None,
                )
                assert response.status_code == 200
                chunks = [chunk async for chunk in response.body_iterator]
                assert any("response.completed" in (c.decode() if isinstance(c, bytes) else c) for c in chunks)
                # 关键断言（方案 D）：能力缺失不记上游失败、不发「叶子故障」通知
                mark_fail.assert_not_called()
                notify_fo.assert_not_called()
                mark_success.assert_called_once_with("ok-leaf")
        finally:
            adapter._native_log = original_log

    asyncio.run(scenario())
    print("✅ 内部能力缺失不记上游失败也不发故障通知")


if __name__ == "__main__":
    test_facade_is_idempotent()
    test_raw_stream_satisfies_native_contract()
    test_raw_call_returns_responses_json()
    test_upstream_error_is_visible_to_executor()
    test_internal_capability_error_classification()
    test_native_stream_failover_to_chat_leaf_recovers()
    test_internal_capability_error_does_not_mark_channel_failure_or_notify()
    print("🎉 Responses 能力外观与错误分类单测全部通过")
