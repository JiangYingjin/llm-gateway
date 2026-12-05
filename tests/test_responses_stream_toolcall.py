#!/usr/bin/env python3
"""验证 2026-09-14 修复：/responses 兼容面把 chat-completions 流式 tool_calls 正确聚合。

背景：`adapters/responses.py::_stream` 原按 tool_call `id` 聚合，但 OpenAI 流式规范只在
首个分片带 id、后续参数分片只带 `index`。结果每个参数分片都新建一个 function_call
（随机 call_<hex> id/空 name），落到 Codex 历史里就碎裂成几十个假工具调用，下一轮
上游（DeepSeek Responses）报 400 "No tool output found for tool call call_xxx"。

本测试直接驱动 `_stream`，断言同一 index 的分片聚合成单个 function_call。

用法: python3 test_responses_stream_toolcall.py
"""

import asyncio
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.adapters.responses import _nonstream, _stream  # noqa: E402


class _FakeResp:
    def __init__(self, events):
        self.body_iterator = self._iter(events)

    async def _iter(self, events):
        for ev in events:
            yield ev


def _chat_chunk(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


def _run_stream(events):
    async def _collect():
        resp = _stream(_FakeResp(events))
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        return out
    return asyncio.run(_collect())


def _parse_events(lines):
    parsed = []
    for line in lines:
        if line.startswith("event: ") or line.startswith("data: "):
            pass
        for seg in line.split("\n"):
            if seg.startswith("data: "):
                try:
                    parsed.append(json.loads(seg[6:]))
                except json.JSONDecodeError:
                    pass
    return parsed


def _events_for_single_tool_call():
    return [
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_real123", "type": "function",
             "function": {"name": "exec_command", "arguments": ""}}]}}], "object": "chat.completion.chunk"}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "{\"cmd\": "}}]}}], "object": "chat.completion.chunk"}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "\"ls ~/proj\""}}]}}], "object": "chat.completion.chunk"}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "}"}}]}}], "object": "chat.completion.chunk"}),
        _chat_chunk({"choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}}),
        b"data: [DONE]\n\n",
    ]


def test_single_tool_call_aggregated():
    events = _parse_events(_run_stream(_events_for_single_tool_call()))
    added = [e for e in events if e.get("type") == "response.output_item.added"
             and e.get("item", {}).get("type") == "function_call"]
    assert len(added) == 1, f"应只新建 1 个 function_call，实际 {len(added)}: {added}"
    assert added[0]["item"]["id"] == "call_real123", added[0]
    assert added[0]["item"]["name"] == "exec_command", added[0]
    completed = [e for e in events if e.get("type") == "response.completed"][-1]
    fcs = [i for i in completed["response"]["output"] if i["type"] == "function_call"]
    assert len(fcs) == 1, fcs
    assert fcs[0]["call_id"] == "call_real123", fcs
    assert fcs[0]["name"] == "exec_command", fcs
    assert fcs[0]["arguments"] == '{"cmd": "ls ~/proj"}', fcs
    assert "_synth_id" not in fcs[0], fcs


def test_two_tool_calls_interleaved():
    events = [
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_a", "type": "function",
             "function": {"name": "exec_command", "arguments": "{\"cmd\""}},
            {"index": 1, "id": "call_b", "type": "function",
             "function": {"name": "write_stdin", "arguments": "{\"data\""}}]}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": ": 1}"}},
            {"index": 1, "function": {"arguments": ": 2}"}}]}}]}),
        _chat_chunk({"choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": "tool_calls"}], "usage": {}}),
        b"data: [DONE]\n\n",
    ]
    parsed = _parse_events(_run_stream(events))
    completed = [e for e in parsed if e.get("type") == "response.completed"][-1]
    fcs = [i for i in completed["response"]["output"] if i["type"] == "function_call"]
    assert len(fcs) == 2, fcs
    by_id = {f["call_id"]: f for f in fcs}
    assert by_id["call_a"]["arguments"] == '{"cmd": 1}', fcs
    assert by_id["call_b"]["arguments"] == '{"data": 2}', fcs
    assert by_id["call_a"]["name"] == "exec_command", fcs
    assert by_id["call_b"]["name"] == "write_stdin", fcs


def test_no_id_fallback_stable():
    """首个分片无 id 时，所有分片仍聚合成 1 个（合成 id 稳定），不再每片新建。"""
    events = [
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"name": "f", "arguments": "a"}}]}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "b"}}]}}]}),
        _chat_chunk({"choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": "tool_calls"}], "usage": {}}),
        b"data: [DONE]\n\n",
    ]
    parsed = _parse_events(_run_stream(events))
    added = [e for e in parsed if e.get("type") == "response.output_item.added"
             and e.get("item", {}).get("type") == "function_call"]
    assert len(added) == 1, added
    completed = [e for e in parsed if e.get("type") == "response.completed"][-1]
    fcs = [i for i in completed["response"]["output"] if i["type"] == "function_call"]
    assert len(fcs) == 1 and fcs[0]["arguments"] == "ab", fcs


def test_reasoning_delta_is_exposed_as_responses_summary():
    """Chat 兼容叶子的 reasoning_content 必须转成 Responses reasoning summary 事件。"""
    events = [
        _chat_chunk({"choices": [{"index": 0, "delta": {
            "reasoning_content": "先分析",
        }}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {
            "reasoning": "再回答",
        }}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {
            "content": "RESPONSES_OK",
        }}]}),
        _chat_chunk({"choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}),
        b"data: [DONE]\n\n",
    ]
    parsed = _parse_events(_run_stream(events))
    added = [e for e in parsed if e.get("type") == "response.output_item.added"
             and e.get("item", {}).get("type") == "reasoning"]
    assert len(added) == 1, added
    deltas = [e for e in parsed if e.get("type") == "response.reasoning_summary_text.delta"]
    assert [e["delta"] for e in deltas] == ["先分析", "再回答"], deltas
    completed = [e for e in parsed if e.get("type") == "response.completed"][-1]
    reasoning = [i for i in completed["response"]["output"] if i["type"] == "reasoning"]
    messages = [i for i in completed["response"]["output"] if i["type"] == "message"]
    assert reasoning[0]["summary"][0]["text"] == "先分析再回答", reasoning
    assert messages[0]["content"][0]["text"] == "RESPONSES_OK", messages


def test_reasoning_content_is_exposed_in_nonstream_response():
    class _FakeBody:
        body = json.dumps({
            "choices": [{"message": {
                "reasoning_content": "兼容摘要",
                "content": "OK",
            }}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }).encode()

    payload = json.loads(_nonstream(_FakeBody(), {"model": "dsv4f"}).body)
    assert payload["output"][0]["type"] == "reasoning", payload
    assert payload["output"][0]["summary"][0]["text"] == "兼容摘要", payload
    assert payload["output"][1]["content"][0]["text"] == "OK", payload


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
