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


def test_native_log_computes_tps(monkeypatch):
    import time
    from gateway.observability_responses import record_native_response

    captured_usage = []
    monkeypatch.setattr(
        "gateway.observability_responses.write_usage_log",
        lambda **kwargs: captured_usage.append(kwargs),
    )
    monkeypatch.setattr("gateway.observability_responses.write_chat_log_mongo", lambda **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.stream_log", lambda *args, **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.record_metric", lambda *args: None)

    # 1. 正常流式：elapsed ~ 3.0s, ttft = 1.0s, completion_tokens = 100 -> tps = 50.0
    start = time.time() - 3.0
    record_native_response(
        rid="rid-1",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=start,
        ttft=1.0,
        response={"usage": {"input_tokens": 10, "output_tokens": 100}},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
    )
    assert len(captured_usage) == 1
    call1 = captured_usage[0]
    assert call1["completion_tokens"] == 100
    assert call1["ttft"] == 1.0
    assert call1["tps"] is not None
    # elapsed is roughly 3.0, ttft is 1.0, gen_time ~ 2.0 -> tps ~ 50
    assert 40.0 <= call1["tps"] <= 60.0

    # 2. 非流式或未收到首字 (ttft is None) -> tps is None
    captured_usage.clear()
    record_native_response(
        rid="rid-2",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": False},
        raw_events=[],
        status="ok",
        error="",
        start=time.time() - 2.0,
        ttft=None,
        response={"usage": {"input_tokens": 10, "output_tokens": 50}},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
    )
    assert len(captured_usage) == 1
    assert captured_usage[0]["tps"] is None

    # 3. chunks_count <= 2 (整包瞬时吐出，即使网络延迟使 elapsed - ttft > 0.1) -> 防御触发，tps is None
    captured_usage.clear()
    t_now = time.time()
    record_native_response(
        rid="rid-3",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=t_now - 1.2,
        ttft=1.0,
        response={"usage": {"input_tokens": 10, "output_tokens": 500}},
        text_parts=[],
        reasoning_parts=[],
        tool_calls=[{"function": {"name": "test"}}],
        health_marked=False,
        chunks_count=1,
        stream_duration=0.001,
    )
    assert len(captured_usage) == 1
    assert captured_usage[0]["tps"] is None

    # 4. 真流式采样：chunks_count = 10, stream_duration = 2.0s, output = 100 -> tps = 50.0
    captured_usage.clear()
    record_native_response(
        rid="rid-4",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=t_now - 3.5,
        ttft=1.0,
        response={"usage": {"input_tokens": 10, "output_tokens": 100}},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
        chunks_count=10,
        stream_duration=2.0,
    )
    assert len(captured_usage) == 1
    assert captured_usage[0]["tps"] == 50.0

    # 5. 超出物理极限 (> 1500 TPS) -> 防御触发，置 None
    captured_usage.clear()
    record_native_response(
        rid="rid-5",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=t_now - 2.0,
        ttft=1.0,
        response={"usage": {"input_tokens": 10, "output_tokens": 1000}},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
        chunks_count=4,
        stream_duration=0.1,  # 1000 / 0.1 = 10000 > 1500
    )
    assert len(captured_usage) == 1
    assert captured_usage[0]["tps"] is None

