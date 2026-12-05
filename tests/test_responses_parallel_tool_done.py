#!/usr/bin/env python3
"""并行工具调用只发 function_call_arguments.done 时的参数聚合回归。

背景（2026-11-17 线上故障）：gpt-6-luna 在并行工具调用时**不发**
`response.function_call_arguments.delta`，只发 `.done` / `output_item.done`
（携带完整 arguments）。网关两条聚合路径都只认 delta，导致并行调用
arguments 全为空字符串，客户端报 "required parameter missing"。

覆盖：
1. `_iter_responses_events`（chat/completions 兼容路径，SSE 与 WS 共用）
2. `NativeResponsesAccumulator`（/v1/responses 原生路径日志与聚合）
3. 部分 call 走 delta、部分只走 done 的混合场景（按 index 归位）
"""

import asyncio
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _events_done_only():
    """实测 gpt-6-luna 并行调用的真实事件序列（每项：added → arguments.done → item.done）。"""
    items = [
        ("fc_1", "call_1", "get_weather", '{"city": "北京"}'),
        ("fc_2", "call_2", "get_time", '{"tz": "UTC"}'),
        ("fc_3", "call_3", "get_price", '{"ticker": "AAPL"}'),
    ]
    events = []
    for idx, (fid, cid, name, args) in enumerate(items):
        events.append({"type": "response.output_item.added", "output_index": idx,
                       "item": {"type": "function_call", "id": fid, "call_id": cid,
                                "name": name, "arguments": "", "status": "in_progress"}})
        events.append({"type": "response.function_call_arguments.done",
                       "item_id": fid, "output_index": idx, "arguments": args})
        events.append({"type": "response.output_item.done", "output_index": idx,
                       "item": {"type": "function_call", "id": fid, "call_id": cid,
                                "name": name, "arguments": args, "status": "completed"}})
    events.append({"type": "response.completed",
                   "response": {"id": "resp_x", "status": "completed", "usage": {}}})
    return events


def _events_mixed_delta_and_done():
    """call 0 走 delta，call 1 只走 done —— 必须各自归位。"""
    return [
        {"type": "response.output_item.added", "output_index": 0,
         "item": {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "exec"}},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_a", "delta": '{"cmd":'},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_a", "delta": ' "ls"}'},
        {"type": "response.output_item.added", "output_index": 1,
         "item": {"type": "function_call", "id": "fc_b", "call_id": "call_b", "name": "write"}},
        {"type": "response.function_call_arguments.done", "item_id": "fc_b", "arguments": '{"data": "x"}'},
        {"type": "response.completed", "response": {"id": "resp_y", "status": "completed", "usage": {}}},
    ]


async def _aiter(events):
    for e in events:
        yield e


def _collect_ends(events):
    from gateway.events import EventKind
    from gateway.providers.openai_responses import _iter_responses_events

    async def run():
        cfg = {"base_url": "http://127.0.0.1:1", "model_name": "m",
               "channel": "codex", "_leaf_model": "gpt-6-luna"}
        out = []
        async for ev in _iter_responses_events(
            _aiter(events), config=cfg, model_name="m",
            upstream_url="http://127.0.0.1:1/responses", payload={},
        ):
            if ev.kind is EventKind.TOOL_CALL_END:
                out.append(ev.payload)
        return out

    return asyncio.run(run())


def test_done_only_parallel_calls_keep_arguments():
    ends = _collect_ends(_events_done_only())
    assert len(ends) == 3, ends
    got = {e["index"]: e["function"]["arguments"] for e in ends}
    assert got[0] == '{"city": "北京"}', ends
    assert got[1] == '{"tz": "UTC"}', ends
    assert got[2] == '{"ticker": "AAPL"}', ends


def test_mixed_delta_and_done_are_indexed_by_item_id():
    ends = _collect_ends(_events_mixed_delta_and_done())
    assert len(ends) == 2, ends
    got = {e["index"]: e["function"]["arguments"] for e in ends}
    assert got[0] == '{"cmd": "ls"}', ends
    assert got[1] == '{"data": "x"}', ends


def test_native_accumulator_done_only():
    from gateway.responses_native import NativeResponsesAccumulator

    acc = NativeResponsesAccumulator(lambda _c: None)
    for e in _events_done_only():
        acc.consume(e)
    result = acc.finalize()
    assert not result.error, result.error
    args = [tc["function"]["arguments"] for tc in result.tool_calls]
    assert args == ['{"city": "北京"}', '{"tz": "UTC"}', '{"ticker": "AAPL"}'], result.tool_calls


def test_native_accumulator_mixed():
    from gateway.responses_native import NativeResponsesAccumulator

    acc = NativeResponsesAccumulator(lambda _c: None)
    for e in _events_mixed_delta_and_done():
        acc.consume(e)
    result = acc.finalize()
    args = [tc["function"]["arguments"] for tc in result.tool_calls]
    assert args == ['{"cmd": "ls"}', '{"data": "x"}'], result.tool_calls


def test_tool_call_delta_index_points_at_own_call():
    """delta 事件必须带自己的 index，不能一律指向最后一个 call。"""
    from gateway.events import EventKind
    from gateway.providers.openai_responses import _iter_responses_events

    events = [
        {"type": "response.output_item.added", "output_index": 0,
         "item": {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "a"}},
        {"type": "response.output_item.added", "output_index": 1,
         "item": {"type": "function_call", "id": "fc_b", "call_id": "call_b", "name": "b"}},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_a", "delta": "A"},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_b", "delta": "B"},
        {"type": "response.completed", "response": {"id": "r", "status": "completed", "usage": {}}},
    ]

    async def run():
        cfg = {"base_url": "http://127.0.0.1:1", "model_name": "m",
               "channel": "codex", "_leaf_model": "gpt-6-luna"}
        deltas = []
        ends = []
        async for ev in _iter_responses_events(
            _aiter(events), config=cfg, model_name="m",
            upstream_url="http://127.0.0.1:1/responses", payload={},
        ):
            if ev.kind is EventKind.TOOL_CALL_DELTA:
                deltas.append((ev.payload["index"], ev.payload["function"]["arguments"]))
            elif ev.kind is EventKind.TOOL_CALL_END:
                ends.append((ev.payload["index"], ev.payload["function"]["arguments"]))
        return deltas, ends

    deltas, ends = asyncio.run(run())
    assert deltas == [(0, "A"), (1, "B")], deltas
    assert ends == [(0, "A"), (1, "B")], ends


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
