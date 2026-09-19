import asyncio
from unittest import mock

from gateway.events import Event, EventKind
from gateway.observability import RequestContext, RequestLifecycle
from gateway.request_executor import RequestExecutor, classify_upstream_error


def _run(coro):
    return asyncio.run(coro)


def test_error_status_parser_accepts_provider_parenthesized_status():
    assert classify_upstream_error("openai-chat-completions API error (429)") == "quota"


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
        success.assert_called_once_with("b")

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
        failure.assert_called_once_with("a", "upstream HTTP 400")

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
