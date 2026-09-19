import asyncio
from unittest import mock

from gateway.providers.responses_transport import (
    ResponsesTransportDispatcher,
    ResponsesTransportPlan,
)


class _RecordingRunner:
    def __init__(self, event):
        self.event = event
        self.calls = 0

    async def run(self, config, base_url, model_name, plan):
        self.calls += 1
        yield self.event


def test_non_oauth_responses_defaults_to_sse_with_historical_retries():
    plan = ResponsesTransportPlan.from_config({})

    assert plan.kind == "sse"
    assert plan.sse_connect_retries == 2
    assert plan.ttft_retries == 8
    assert plan.auto_fallback is False


def test_oauth_auto_prefers_websocket_and_disables_sse_ttft_retry():
    plan = ResponsesTransportPlan.from_config({"oauth_provider": "openai-codex"}, "session-1")

    assert plan.kind == "websocket"
    assert plan.sse_connect_retries == 0
    assert plan.ttft_retries == 0
    assert plan.auto_fallback is True


def test_auto_transport_uses_sse_after_session_ws_fallback():
    with mock.patch(
        "gateway.providers.responses_transport.is_ws_fallback", return_value=True,
    ):
        plan = ResponsesTransportPlan.from_config({
            "oauth_provider": "openai-codex",
            "transport": "auto",
            "ws_idle_timeout": 42,
        }, "session-1")

    assert plan.kind == "sse"
    assert plan.auto_fallback is True
    assert plan.ws_idle_timeout == 42


def test_explicit_websocket_does_not_enable_auto_fallback():
    plan = ResponsesTransportPlan.from_config({
        "oauth_provider": "openai-codex", "transport": "websocket",
    })

    assert plan.kind == "websocket"
    assert plan.auto_fallback is False


def test_dispatcher_selects_runner_from_transport_plan():
    sse_runner = _RecordingRunner("sse")
    ws_runner = _RecordingRunner("websocket")
    dispatcher = ResponsesTransportDispatcher(
        sse_runner=sse_runner,
        websocket_runner=ws_runner,
        session="session-1",
    )

    async def collect(plan):
        return [
            event async for event in dispatcher.run({}, "https://example.test", "model", plan)
        ]

    sse_events = asyncio.run(collect(ResponsesTransportPlan.from_config({})))
    ws_events = asyncio.run(collect(ResponsesTransportPlan.from_config({
        "oauth_provider": "openai-codex",
        "transport": "websocket",
    })))

    assert sse_events == ["sse"]
    assert ws_events == ["websocket"]
    assert sse_runner.calls == 1
    assert ws_runner.calls == 1
