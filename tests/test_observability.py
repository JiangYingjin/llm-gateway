from gateway.events import Event, EventKind
from gateway.observability import RequestContext, RequestLifecycle


def test_request_lifecycle_records_attempts_and_failover():
    lifecycle = RequestLifecycle(RequestContext(
        request_id="req-1", model="demo", requested_protocol="openai-responses",
    ))

    lifecycle.begin_attempt(
        {"_leaf_model": "first", "channel": "a"},
        protocol="openai-chat-completions",
    )
    lifecycle.failover("retryable: HTTP 500", {
        "_leaf_model": "second", "channel": "b",
    }, protocol="openai-chat-completions")
    ctx = lifecycle.finish(status="ok", termination="completed")

    assert ctx.attempt == 2
    assert ctx.failover_count == 1
    assert ctx.leaf_model == "second"
    assert [item["status"] for item in ctx.attempt_history] == ["failover", "ok"]
    assert ctx.attempt_history[0]["error"] == "retryable: HTTP 500"
    assert ctx.leaf_protocol == "openai-chat-completions"
    assert ctx.conversion_mode == "compatibility"


def test_request_lifecycle_records_explicit_conversion_metadata():
    lifecycle = RequestLifecycle(RequestContext(requested_protocol="openai-responses"))
    lifecycle.begin_attempt({
        "_leaf_model": "chat-leaf",
        "channel": "a",
        "protocol": "openai-chat-completions",
        "_conversion_mode": "responses-to-chat",
        "_conversion_loss": ["reasoning_downgrade"],
    })
    ctx = lifecycle.finish()

    assert ctx.leaf_protocol == "openai-chat-completions"
    assert ctx.conversion_mode == "responses-to-chat"
    assert ctx.conversion_loss == ["reasoning_downgrade"]
    assert ctx.attempt_history[0]["conversion_loss"] == ["reasoning_downgrade"]


def test_request_lifecycle_observes_events_and_finish_is_idempotent():
    lifecycle = RequestLifecycle(RequestContext(request_id="req-2"))
    lifecycle.begin_attempt({"_leaf_model": "demo", "channel": "a"}, protocol="chat")

    lifecycle.observe_event(Event(EventKind.TEXT_DELTA, "hello", {"completion_tokens": 1}))
    lifecycle.observe_event(Event(EventKind.GENERATION_ID, "generation-1"))
    first = lifecycle.finish(status="ok", termination="completed")
    lifecycle.finish(status="error", error="late error")

    assert first.ttft is not None
    assert first.usage == {"completion_tokens": 1}
    assert first.generation_id == "generation-1"
    assert first.status == "ok"
    assert first.termination == "completed"


def test_request_lifecycle_records_aborted_termination():
    lifecycle = RequestLifecycle()
    lifecycle.begin_attempt({"_leaf_model": "demo"})
    lifecycle.observe_event(Event(EventKind.ABORTED))
    ctx = lifecycle.finish(status="error", termination="client_cancelled")

    assert ctx.termination == "client_cancelled"
    assert ctx.attempt_history[-1]["status"] == "error"
