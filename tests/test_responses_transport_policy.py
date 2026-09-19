from unittest import mock

from gateway.providers.responses_transport import ResponsesTransportPlan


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
