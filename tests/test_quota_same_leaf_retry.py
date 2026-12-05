#!/usr/bin/env python3
"""验证 429 无其它候选时的同叶子短退避重试。

覆盖：
1. 429 → 重试 → 第 3 次成功
2. 429 → 重试耗尽 → 最终报错
3. 500（非 quota）→ 不重试，直接失败
4. 已输出（emitted）后的 429 → 不重试
"""
import asyncio
import sys

import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gateway.request_executor as re_mod
from gateway.request_executor import RequestExecutor, SAME_LEAF_QUOTA_RETRIES
from gateway.events import Event, EventKind

_real_sleep = asyncio.sleep


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """避免副作用：不写上游健康状态；不真等退避。

    必须用 fixture + monkeypatch 作用域内替换：直接改 asyncio.sleep 会污染
    同进程内后续测试（曾导致 transport first-event 计时用例在全量运行时失败）。
    """
    monkeypatch.setattr(re_mod, "up_mark_failure", lambda *a, **k: None)
    monkeypatch.setattr(re_mod, "up_mark_success", lambda *a, **k: None)

    async def _fast_sleep(_delay):
        await _real_sleep(0)

    monkeypatch.setattr(re_mod.asyncio, "sleep", _fast_sleep)

ERR_429 = 'openai-responses API error (429): {"error":{"code":429,"message":"Resource has been exhausted","status":"RESOURCE_EXHAUSTED"}}'
ERR_500 = "openai-chat-completions API error (500): upstream exploded"


def make_executor(script):
    cfg = {"_leaf_model": "test/leaf", "model_name": "test-model"}
    provider = object()
    calls = {"n": 0}

    async def generate(_provider, _config):
        i = calls["n"]
        calls["n"] += 1
        outcome = script[min(i, len(script) - 1)]
        if outcome == "429":
            yield Event(EventKind.UPSTREAM_ERROR, ERR_429, None, {"phase": "before_emit"})
            return
        if outcome == "500":
            yield Event(EventKind.UPSTREAM_ERROR, ERR_500, None, {"phase": "before_emit"})
            return
        yield Event(EventKind.TEXT_DELTA, "OK")
        yield Event(EventKind.FINISH, None)

    executor = RequestExecutor(provider, cfg, {}, lambda _pn, _c: provider)
    return executor, calls, generate


def run(script):
    executor, calls, generate = make_executor(script)

    async def go():
        events = []
        async for event in executor.execute(generate, model="test-model"):
            events.append(event)
        return events

    return asyncio.run(go()), calls


def test_retry_then_success():
    events, calls = run(["429", "429", "ok"])
    assert calls["n"] == 1 + SAME_LEAF_QUOTA_RETRIES, calls
    assert any(e.kind is EventKind.TEXT_DELTA and e.payload == "OK" for e in events), events
    print("PASS retry_then_success calls=%d" % calls["n"])


def test_retry_exhausted():
    events, calls = run(["429"])
    assert calls["n"] == 1 + SAME_LEAF_QUOTA_RETRIES, calls
    assert events and events[-1].kind is EventKind.UPSTREAM_ERROR, events
    assert "429" in str(events[-1].payload)
    print("PASS retry_exhausted calls=%d" % calls["n"])


def test_non_quota_no_retry():
    events, calls = run(["500"])
    assert calls["n"] == 1, calls
    assert events and events[-1].kind is EventKind.UPSTREAM_ERROR, events
    print("PASS non_quota_no_retry calls=%d" % calls["n"])


def test_after_emit_no_retry():
    """先发一个 delta 再 429：已输出不能重放。"""
    cfg = {"_leaf_model": "test/leaf", "model_name": "test-model"}
    provider = object()
    calls = {"n": 0}

    async def generate(_p, _c):
        calls["n"] += 1
        yield Event(EventKind.TEXT_DELTA, "partial")
        yield Event(EventKind.UPSTREAM_ERROR, ERR_429, None, {"phase": "after_emit"})

    executor = RequestExecutor(provider, cfg, {}, lambda _pn, _c: provider)

    async def go():
        events = []
        async for event in executor.execute(generate, model="test-model"):
            events.append(event)
        return events

    events = asyncio.run(go())
    assert calls["n"] == 1, calls
    assert events[-1].kind is EventKind.UPSTREAM_ERROR
    print("PASS after_emit_no_retry calls=%d" % calls["n"])


if __name__ == "__main__":
    test_retry_then_success()
    test_retry_exhausted()
    test_non_quota_no_retry()
    test_after_emit_no_retry()
    print("all quota retry tests passed")