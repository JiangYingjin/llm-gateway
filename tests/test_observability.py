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


def test_request_lifecycle_snapshot_is_independent():
    lifecycle = RequestLifecycle(RequestContext(request_id="req-snap"))
    lifecycle.begin_attempt({"_leaf_model": "first", "channel": "a"})
    lifecycle.failover("retryable: HTTP 500", {"_leaf_model": "second", "channel": "b"})
    lifecycle.finish(status="ok")

    snapshot = lifecycle.snapshot_attempts()
    snapshot[0]["status"] = "mutated"

    assert lifecycle.ctx.attempt_history[0]["status"] == "failover"
    assert snapshot is not lifecycle.ctx.attempt_history


def test_chat_log_persists_attempt_metadata(monkeypatch):
    from gateway.logging import completions

    inserted = []

    class _Collection:
        def insert_one(self, doc):
            inserted.append(doc)

    class _DB(dict):
        def __getitem__(self, key):
            return _Collection()

    monkeypatch.setattr(completions, "CHAT_COMPLETIONS_LOG_MONGO", True)
    monkeypatch.setattr(completions, "mongo_db", lambda _name: _DB())

    attempts = [
        {"attempt": 1, "leaf_model": "first", "status": "failover", "error": "HTTP 500"},
        {"attempt": 2, "leaf_model": "second", "status": "ok", "error": ""},
    ]
    completions._write(
        "rid-attempts", "demo", {"messages": [{"role": "user", "content": "hi"}]},
        "ok", "", {"prompt_tokens": 1, "completion_tokens": 1}, None, None,
        1.0, 0.1, "ok", "openai-chat-completions", "", None, None, None, "",
        attempts=attempts, failover_count=1, termination="completed",
        transport="sse", client_surface="chat",
    )

    doc = inserted[0]
    assert doc["attempts_recorded"] is True
    assert doc["failover_count"] == 1
    assert [item["leaf_model"] for item in doc["attempts"]] == ["first", "second"]
    assert doc["termination"] == "completed"
    assert doc["transport"] == "sse"
    assert doc["client_surface"] == "chat"


def test_chat_log_omits_single_attempt_array(monkeypatch):
    from gateway.logging import completions

    inserted = []

    class _Collection:
        def insert_one(self, doc):
            inserted.append(doc)

    class _DB(dict):
        def __getitem__(self, key):
            return _Collection()

    monkeypatch.setattr(completions, "CHAT_COMPLETIONS_LOG_MONGO", True)
    monkeypatch.setattr(completions, "mongo_db", lambda _name: _DB())

    completions._write(
        "rid-single", "demo", {"messages": []}, "", "", None, None, None,
        1.0, None, "ok", "openai-chat-completions", "", None, None, None, "",
        attempts=[{"attempt": 1, "leaf_model": "only", "status": "ok"}],
        failover_count=0,
    )

    doc = inserted[0]
    assert doc["attempts_recorded"] is True
    assert doc["failover_count"] == 0
    assert "attempts" not in doc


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


def test_native_log_lifecycle_none_creates_default(monkeypatch):
    """lifecycle=None 时 record_native_response 应自建兼容 RequestLifecycle。"""
    import time
    from gateway.observability_responses import record_native_response

    captured_mongo = []
    monkeypatch.setattr("gateway.observability_responses.write_usage_log", lambda **kwargs: None)
    monkeypatch.setattr(
        "gateway.observability_responses.write_chat_log_mongo",
        lambda **kwargs: captured_mongo.append(kwargs),
    )
    monkeypatch.setattr("gateway.observability_responses.stream_log", lambda *args, **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.record_metric", lambda *args: None)

    record_native_response(
        rid="rid-lifecycle-none",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=time.time() - 1.0,
        ttft=0.5,
        response={"usage": {"input_tokens": 10, "output_tokens": 20}},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        lifecycle=None,
        health_marked=False,
    )
    assert len(captured_mongo) == 1
    # 自建 lifecycle 应写入默认 requested_protocol
    assert captured_mongo[0]["requested_protocol"] == "openai-responses"
    assert captured_mongo[0]["leaf_protocol"] == "openai-responses"


def test_native_log_status_error_marks_failure(monkeypatch):
    """status=error 时 health_marked=True 应调用 mark_failure 而非 mark_success。"""
    import time
    from gateway.observability_responses import record_native_response

    success_calls = []
    failure_calls = []
    monkeypatch.setattr(
        "gateway.observability_responses.up_mark_success",
        lambda ch: success_calls.append(ch),
    )
    monkeypatch.setattr(
        "gateway.observability_responses.up_mark_failure",
        lambda ch, err: failure_calls.append((ch, err)),
    )
    monkeypatch.setattr("gateway.observability_responses.write_usage_log", lambda **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.write_chat_log_mongo", lambda **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.stream_log", lambda *args, **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.record_metric", lambda *args: None)

    record_native_response(
        rid="rid-error",
        data={"model": "test-model"},
        config={"channel": "test-ch"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="error",
        error="upstream timeout",
        start=time.time() - 1.0,
        ttft=None,
        response={},
        text_parts=[],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=True,
    )
    assert success_calls == []
    assert len(failure_calls) == 1
    assert failure_calls[0][0] == "test-model"
    assert "timeout" in failure_calls[0][1]


def test_native_log_usage_missing_skips_usage_log(monkeypatch):
    """usage 缺失时 write_usage_log 不应被调用，但 Mongo 日志仍写入。"""
    import time
    from gateway.observability_responses import record_native_response

    usage_calls = []
    mongo_calls = []
    monkeypatch.setattr(
        "gateway.observability_responses.write_usage_log",
        lambda **kwargs: usage_calls.append(kwargs),
    )
    monkeypatch.setattr(
        "gateway.observability_responses.write_chat_log_mongo",
        lambda **kwargs: mongo_calls.append(kwargs),
    )
    monkeypatch.setattr("gateway.observability_responses.stream_log", lambda *args, **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.record_metric", lambda *args: None)

    record_native_response(
        rid="rid-no-usage",
        data={"model": "test-model"},
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": True},
        raw_events=[{}],
        status="ok",
        error="",
        start=time.time() - 1.0,
        ttft=None,
        response={},
        text_parts=["hello"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
    )
    assert usage_calls == []
    assert len(mongo_calls) == 1


def test_native_log_pricing_missing_still_writes_usage(monkeypatch):
    """pricing 缺失时 write_usage_log 仍应写入，cost 字段为 0。"""
    import time
    from gateway.observability_responses import record_native_response

    usage_calls = []
    monkeypatch.setattr(
        "gateway.observability_responses.write_usage_log",
        lambda **kwargs: usage_calls.append(kwargs),
    )
    monkeypatch.setattr("gateway.observability_responses.write_chat_log_mongo", lambda **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.stream_log", lambda *args, **kwargs: None)
    monkeypatch.setattr("gateway.observability_responses.record_metric", lambda *args: None)

    record_native_response(
        rid="rid-no-pricing",
        data={"model": "test-model"},
        # config 中无 pricing 字段
        config={"channel": "test"},
        provider_name="openai-responses",
        preset="",
        upstream_url="http://upstream",
        payload={"stream": False},
        raw_events=[],
        status="ok",
        error="",
        start=time.time() - 1.0,
        ttft=None,
        response={"usage": {"input_tokens": 5, "output_tokens": 10}},
        text_parts=["hi"],
        reasoning_parts=[],
        tool_calls=[],
        health_marked=False,
    )
    assert len(usage_calls) == 1
    assert usage_calls[0]["cost_usd"] == 0
    assert usage_calls[0]["prompt_tokens"] == 5

