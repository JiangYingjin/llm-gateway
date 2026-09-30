import asyncio
from unittest import mock

from gateway.events import Event, EventKind
from gateway.providers.responses_transport import (
    ResponsesRequestBuilder,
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


class _SequenceRunner:
    def __init__(self, *events):
        self.events = events
        self.calls = 0

    async def run(self, config, base_url, model_name, plan):
        self.calls += 1
        for event in self.events:
            yield event


class _CredentialProvider:
    def auth_headers(self, config):
        return {
            "Authorization": "Bearer oauth-token",
            "chatgpt-account-id": "account-1",
        }


def test_non_oauth_responses_defaults_to_sse_with_bounded_first_event_retry():
    plan = ResponsesTransportPlan.from_config({})

    assert plan.kind == "sse"
    assert plan.ttft_timeout == 20.0
    assert plan.sse_connect_retries == 2
    assert plan.ttft_retries == 1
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
    ws_runner = _RecordingRunner(Event(EventKind.TEXT_DELTA, "websocket"))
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
    assert ws_events[0].payload == "websocket"
    assert sse_runner.calls == 1
    assert ws_runner.calls == 1


def test_auto_ws_before_output_error_falls_back_to_sse_in_same_request():
    ws_runner = _RecordingRunner(Event(
        EventKind.UPSTREAM_ERROR,
        "Codex WS 8s 内未收到首个输出事件",
        meta={"phase": "before_emit"},
    ))
    sse_runner = _RecordingRunner("sse")
    dispatcher = ResponsesTransportDispatcher(
        sse_runner=sse_runner,
        websocket_runner=ws_runner,
        session="session-1",
    )

    async def collect():
        return [
            event async for event in dispatcher.run(
                {"oauth_provider": "openai-codex", "transport": "auto"},
                "https://example.test",
                "model",
                ResponsesTransportPlan.from_config(
                    {"oauth_provider": "openai-codex", "transport": "auto"},
                    "session-1",
                ),
            )
        ]

    assert asyncio.run(collect()) == ["sse"]
    assert ws_runner.calls == 1
    assert sse_runner.calls == 1


def test_auto_ws_does_not_fallback_after_visible_output():
    ws_runner = _SequenceRunner(
        Event(EventKind.TEXT_DELTA, "partial"),
        Event(EventKind.UPSTREAM_ERROR, "late failure", meta={"phase": "before_emit"}),
    )
    sse_runner = _RecordingRunner("sse")
    dispatcher = ResponsesTransportDispatcher(
        sse_runner=sse_runner,
        websocket_runner=ws_runner,
        session="session-1",
    )

    async def collect():
        return [
            event async for event in dispatcher.run(
                {"oauth_provider": "openai-codex", "transport": "auto"},
                "https://example.test",
                "model",
                ResponsesTransportPlan.from_config(
                    {"oauth_provider": "openai-codex", "transport": "auto"},
                    "session-1",
                ),
            )
        ]

    events = asyncio.run(collect())
    assert [event.kind for event in events] == [EventKind.TEXT_DELTA, EventKind.UPSTREAM_ERROR]
    assert sse_runner.calls == 0


def test_explicit_ws_keeps_before_output_error():
    ws_runner = _RecordingRunner(Event(
        EventKind.UPSTREAM_ERROR,
        "Codex WS 8s 内未收到首个输出事件",
        meta={"phase": "before_emit"},
    ))
    sse_runner = _RecordingRunner("sse")
    dispatcher = ResponsesTransportDispatcher(
        sse_runner=sse_runner,
        websocket_runner=ws_runner,
        session="session-1",
    )

    async def collect():
        return [
            event async for event in dispatcher.run(
                {"oauth_provider": "openai-codex", "transport": "websocket"},
                "https://example.test",
                "model",
                ResponsesTransportPlan.from_config(
                    {"oauth_provider": "openai-codex", "transport": "websocket"},
                    "session-1",
                ),
            )
        ]

    events = asyncio.run(collect())
    assert events[0].kind is EventKind.UPSTREAM_ERROR
    assert sse_runner.calls == 0


def test_request_builder_unifies_static_and_oauth_headers():
    builder = ResponsesRequestBuilder(
        session="session-1",
        credential_factory=lambda _config: _CredentialProvider(),
        user_agent_factory=lambda: "test-agent",
        default_base_url="https://default.example",
        api_key="default-key",
    )

    static_body = {"input": [], "metadata": {"trace": "keep"}}
    static = builder.build(
        {"api_key": "static-key", "path": "responses"},
        static_body,
        stream=False,
    )
    assert static.url == "https://default.example/responses"
    assert static.headers["Authorization"] == "Bearer static-key"
    assert static.payload["stream"] is False
    assert static.payload["metadata"] == static_body["metadata"]
    assert "Accept" not in static.headers

    oauth = builder.build(
        {"oauth_provider": "openai-codex", "base_url": "https://oauth.example"},
        {"input": [], "max_output_tokens": 10},
        model_name="codex-model",
        stream=True,
        accept_event_stream=True,
        codex_defaults=True,
    )
    assert oauth.url == "https://oauth.example/responses"
    assert oauth.headers["Authorization"] == "Bearer oauth-token"
    assert oauth.headers["session-id"] == "session-1"
    assert oauth.headers["Accept"] == "text/event-stream"
    assert oauth.payload["model"] == "codex-model"
    assert oauth.payload["stream"] is True
    assert oauth.payload["store"] is False
    assert "max_output_tokens" not in oauth.payload
