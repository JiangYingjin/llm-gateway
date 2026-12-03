import asyncio
from unittest import mock

import pytest

from gateway import request_executor as re
from gateway.events import Event, EventKind
from gateway.observability import RequestContext, RequestLifecycle
from gateway.request_executor import RequestExecutor, classify_upstream_error


def _run(coro):
    return asyncio.run(coro)


def test_auth_error_fans_out_to_all_channel_endpoints(monkeypatch):
    calls = []
    monkeypatch.setattr(re, "endpoints_of_channel", lambda ch: ["or-pi/dsf", "or-ali/dsf"])
    monkeypatch.setattr(re, "up_mark_failure", lambda ep, msg: calls.append(ep))

    re._mark_failure({"_leaf_model": "or-pi/dsf", "channel": "openrouter"}, "HTTP 401 unauthorized")
    assert calls == ["or-pi/dsf", "or-ali/dsf"]


def test_endpoint_error_only_cools_that_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(re, "endpoints_of_channel", lambda ch: ["or-pi/dsf", "or-ali/dsf"])
    monkeypatch.setattr(re, "up_mark_failure", lambda ep, msg: calls.append(ep))

    re._mark_failure({"_leaf_model": "or-pi/dsf", "channel": "openrouter"}, "HTTP 429 too many requests")
    assert calls == ["or-pi/dsf"]


def test_error_status_parser_accepts_provider_parenthesized_status():
    assert classify_upstream_error("openai-chat-completions API error (429)") == "quota"


@pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
def test_client_errors_are_classified_as_client(status):
    assert classify_upstream_error(f"openai-chat-completions API error ({status})") == "client"


OR_404 = (
    'openai-chat-completions API error (404): {"error":{"message":'
    '"No endpoints found for deepseek/deepseek-v4.1-flash-1017."}}'
)


def test_openrouter_no_endpoints_404_is_retryable_only_for_openrouter():
    assert classify_upstream_error(OR_404, channel="openrouter") == "retryable"
    # 同文 404 来自其它通道时，不能改变请求级 4xx 的语义。
    assert classify_upstream_error(OR_404, channel="deepseek") == "client"
    # OpenRouter 的模型/请求级 404 仍按客户端错误处理。
    assert classify_upstream_error(
        'openai-chat-completions API error (404): {"error":{"message":"model not found"}}',
        channel="openrouter",
    ) == "client"


def test_executor_failsover_openrouter_no_endpoints_404():
    async def scenario():
        seen = []

        async def generate(provider, _config):
            seen.append(provider)
            if provider == "first":
                yield Event(EventKind.UPSTREAM_ERROR, OR_404, meta={"phase": "before_emit"})
                return
            yield Event(EventKind.TEXT_DELTA, "ok")

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "or-pi/dsf", "channel": "openrouter"}, "chat"),
            ("second", {"_leaf_model": "or-ali/dsf", "channel": "openrouter"}, "chat"),
        ]), mock.patch("gateway.request_executor.up_mark_failure") as failure, mock.patch(
            "gateway.request_executor.up_mark_success"
        ), mock.patch("gateway.request_executor.notify_failover"):
            events = [event async for event in executor.execute(generate, model="dsf")]

        assert [event.payload for event in events] == ["ok"]
        assert seen == ["first", "second"]
        assert executor.failover_count == 1
        failure.assert_called_once_with("or-pi/dsf", OR_404)

    _run(scenario())


def test_executor_does_not_failover_plain_404():
    async def scenario():
        async def generate(_provider, _config):
            yield Event(
                EventKind.UPSTREAM_ERROR,
                'openai-chat-completions API error (404): {"error":{"message":"model not found"}}',
                meta={"phase": "before_emit"},
            )

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "or-pi/dsf", "channel": "openrouter"}, "chat"),
            ("second", {"_leaf_model": "or-ali/dsf", "channel": "openrouter"}, "chat"),
        ]), mock.patch("gateway.request_executor.up_mark_failure") as failure:
            events = [event async for event in executor.execute(generate, model="dsf")]

        assert len(events) == 1
        assert executor.failover_count == 0
        failure.assert_not_called()

    _run(scenario())


def test_executor_failsover_only_before_emission_for_retryable_error():
    async def scenario():
        seen = []

        async def generate(provider, _config):
            seen.append(provider)
            if provider == "first":
                yield Event(EventKind.UPSTREAM_ERROR, "upstream HTTP 429", meta={"phase": "before_emit"})
                return
            yield Event(EventKind.TEXT_DELTA, "ok")

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "chat"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "chat"),
        ]), mock.patch("gateway.request_executor.up_mark_failure"), mock.patch(
            "gateway.request_executor.up_mark_success"
        ) as success:
            events = [event async for event in executor.execute(generate, model="demo")]

        assert [event.payload for event in events] == ["ok"]
        assert seen == ["first", "second"]
        assert executor.failover_count == 1
        success.assert_called_once_with("second")

    _run(scenario())


def test_executor_does_not_replay_after_output():
    async def scenario():
        seen = []

        async def generate(provider, _config):
            seen.append(provider)
            yield Event(EventKind.TEXT_DELTA, "partial")
            yield Event(EventKind.UPSTREAM_ERROR, "upstream HTTP 500", meta={"phase": "after_emit"})

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "chat"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "chat"),
        ]):
            events = [event async for event in executor.execute(generate, model="demo")]

        assert [event.payload for event in events] == ["partial", "upstream HTTP 500"]
        assert seen == ["first"]
        assert executor.failover_count == 0

    _run(scenario())


def test_executor_does_not_failover_parameter_error():
    async def scenario():
        async def generate(_provider, _config):
            yield Event(EventKind.UPSTREAM_ERROR, "upstream HTTP 400", meta={"phase": "before_emit"})

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "chat"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "chat"),
        ]), mock.patch("gateway.request_executor.up_mark_failure") as failure:
            events = [event async for event in executor.execute(generate, model="demo")]

        assert len(events) == 1
        assert events[0].kind is EventKind.UPSTREAM_ERROR
        assert executor.failover_count == 0
        # 请求级 4xx 不冷却上游（换候选/冷却都无意义）
        failure.assert_not_called()

    _run(scenario())


def test_executor_updates_request_lifecycle_across_failover():
    async def scenario():
        async def generate(provider, _config):
            if provider == "first":
                yield Event(EventKind.UPSTREAM_ERROR, "upstream HTTP 429", meta={"phase": "before_emit"})
                return
            yield Event(EventKind.TEXT_DELTA, "ok")

        lifecycle = RequestLifecycle(RequestContext(request_id="req-executor"))
        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
            lifecycle=lifecycle,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "chat"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "chat"),
        ]), mock.patch("gateway.request_executor.up_mark_failure"), mock.patch(
            "gateway.request_executor.up_mark_success"
        ):
            events = [event async for event in executor.execute(generate, model="demo")]

        assert [event.payload for event in events] == ["ok"]
        assert lifecycle.ctx.attempt == 2
        assert lifecycle.ctx.failover_count == 1
        assert lifecycle.ctx.leaf_model == "second"
        assert [item["status"] for item in lifecycle.ctx.attempt_history] == ["failover", "ok"]

    _run(scenario())


def test_executor_retries_buffered_call_before_client_output():
    async def scenario():
        seen = []

        async def call(provider, _config):
            seen.append(provider)
            if provider == "first":
                return 429, {}, b"rate limited"
            return 200, {}, b'{"id":"ok"}'

        lifecycle = RequestLifecycle(RequestContext(request_id="req-call"))
        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
            lifecycle=lifecycle,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "openai-responses"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "openai-responses"),
        ]), mock.patch("gateway.request_executor.up_mark_failure"), mock.patch(
            "gateway.request_executor.up_mark_success"
        ) as success:
            result = await executor.execute_call(
                call,
                model="demo",
                error_from_result=lambda value: f"HTTP {value[0]}" if value[0] >= 400 else None,
            )

        assert result[0] == 200
        assert seen == ["first", "second"]
        assert executor.failover_count == 1
        assert lifecycle.ctx.status == "ok"
        success.assert_called_once_with("second")

    _run(scenario())


def test_executor_retries_raw_stream_before_output_only():
    async def scenario():
        seen = []

        async def stream(provider, _config):
            seen.append(provider)
            if provider == "first":
                yield {"type": "error", "error": {"message": "HTTP 429"}}
                return
            yield {"type": "response.output_text.delta", "delta": "ok"}

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "openai-responses"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "openai-responses"),
        ]), mock.patch("gateway.request_executor.up_mark_failure"), mock.patch(
            "gateway.request_executor.up_mark_success"
        ):
            chunks = [chunk async for chunk in executor.execute_raw_stream(
                stream,
                model="demo",
                error_from_chunk=lambda chunk: (chunk.get("error") or {}).get("message")
                if chunk.get("type") == "error" else None,
                has_output=lambda chunk: chunk.get("type") == "response.output_text.delta",
            )]

        assert seen == ["first", "second"]
        assert chunks == [{"type": "response.output_text.delta", "delta": "ok"}]
        assert executor.failover_count == 1

    _run(scenario())


def test_executor_does_not_replay_raw_stream_after_visible_control_event():
    async def scenario():
        seen = []

        async def stream(provider, _config):
            seen.append(provider)
            yield {"type": "response.created", "response": {"id": "first"}}
            raise RuntimeError("connection dropped")

        executor = RequestExecutor(
            "first", {"_leaf_model": "first"}, {"model_name": "demo"},
            lambda _protocol, _config: "second", lambda: None,
        )
        with mock.patch.object(executor, "next", side_effect=[
            ("first", {"_leaf_model": "first", "channel": "a"}, "openai-responses"),
            ("second", {"_leaf_model": "second", "channel": "b"}, "openai-responses"),
        ]), mock.patch("gateway.request_executor.up_mark_failure"):
            try:
                [chunk async for chunk in executor.execute_raw_stream(
                    stream,
                    has_output=lambda chunk: bool(chunk.get("type")),
                )]
            except RuntimeError as exc:
                assert str(exc) == "connection dropped"
            else:
                raise AssertionError("expected the post-event stream error")

        assert seen == ["first"]
        assert executor.failover_count == 0

    _run(scenario())
