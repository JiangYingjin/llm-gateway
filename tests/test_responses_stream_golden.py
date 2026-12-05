#!/usr/bin/env python3
"""encode_stream_response() 逐字段 golden 测试。

锁定 Chat→Responses 流式编码的精确事件序列、字段值和 [DONE] 终态。
每个测试用例的期望输出都是完整的事件列表，任何字段变化都会触发失败。
"""

import asyncio
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.responses_compat import encode_stream_response  # noqa: E402


class _FakeResp:
    def __init__(self, events):
        self.body_iterator = self._iter(events)

    async def _iter(self, events):
        for ev in events:
            yield ev


def _chat_chunk(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


def _run_stream(events, model="unknown"):
    async def _collect():
        resp = encode_stream_response(_FakeResp(events), model)
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        return out
    return asyncio.run(_collect())


def _parse_events(lines):
    """解析 SSE 事件流为 [{event, data}, ...]。"""
    parsed = []
    current_event = None
    for line in lines:
        for seg in line.split("\n"):
            if seg.startswith("event: "):
                current_event = seg[7:]
            elif seg.startswith("data: "):
                payload = seg[6:]
                if payload == "[DONE]":
                    parsed.append({"event": current_event, "data": "[DONE]"})
                else:
                    try:
                        parsed.append({"event": current_event, "data": json.loads(payload)})
                    except json.JSONDecodeError:
                        parsed.append({"event": current_event, "data": payload})
                current_event = None
    return parsed


def _events_text_only():
    """纯文本流：无 reasoning、无 tool call。"""
    return [
        _chat_chunk({"choices": [{"index": 0, "delta": {"content": "Hello"}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"content": " world"}}]}),
        _chat_chunk({"choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}),
        b"data: [DONE]\n\n",
    ]


def test_text_only_event_sequence():
    """纯文本流的完整事件序列 golden。"""
    events = _parse_events(_run_stream(_events_text_only()))
    types = [(e["event"], e["data"].get("type")) for e in events if isinstance(e["data"], dict)]
    assert types == [
        ("response.created", "response.created"),
        ("response.in_progress", "response.in_progress"),
        ("response.output_item.added", "response.output_item.added"),
        ("response.content_part.added", "response.content_part.added"),
        ("response.output_text.delta", "response.output_text.delta"),
        ("response.output_text.delta", "response.output_text.delta"),
        ("response.output_text.done", "response.output_text.done"),
        ("response.content_part.done", "response.content_part.done"),
        ("response.output_item.done", "response.output_item.done"),
        ("response.completed", "response.completed"),
    ], f"事件序列不匹配: {types}"


def test_text_only_completed_payload():
    """response.completed 的精确 payload golden。"""
    events = _parse_events(_run_stream(_events_text_only()))
    completed = [e for e in events if e["event"] == "response.completed"][-1]
    data = completed["data"]
    assert data["response"]["usage"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
        "input_tokens_details": {"cached_tokens": 0},
    }, data["response"]["usage"]
    assert len(data["response"]["output"]) == 1
    msg = data["response"]["output"][0]
    assert msg["type"] == "message"
    assert msg["role"] == "assistant"
    assert msg["content"][0] == {"type": "output_text", "text": "Hello world"}


def test_text_only_ids_are_stable():
    """同一流中 resp_id/msg_id 在所有事件中保持一致。"""
    events = _parse_events(_run_stream(_events_text_only()))
    resp_ids = set()
    msg_ids = set()
    for e in events:
        d = e["data"]
        if not isinstance(d, dict):
            continue
        if "response" in d and isinstance(d["response"], dict) and "id" in d["response"]:
            resp_ids.add(d["response"]["id"])
        if "item" in d and isinstance(d["item"], dict) and "id" in d["item"]:
            msg_ids.add(d["item"]["id"])
        if "item_id" in d:
            msg_ids.add(d["item_id"])
    assert len(resp_ids) == 1, f"resp_id 不稳定: {resp_ids}"
    assert len(msg_ids) == 1, f"msg_id 不稳定: {msg_ids}"


def _events_reasoning_and_text():
    """reasoning + text 混合流。"""
    return [
        _chat_chunk({"choices": [{"index": 0, "delta": {"reasoning_content": "思考中"}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"reasoning_content": "…"}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"content": "答案"}}]}),
        _chat_chunk({"choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        b"data: [DONE]\n\n",
    ]


def test_reasoning_event_sequence():
    """reasoning + text 混合流的完整事件序列 golden。"""
    events = _parse_events(_run_stream(_events_reasoning_and_text()))
    types = [(e["event"], e["data"].get("type")) for e in events if isinstance(e["data"], dict)]
    assert types == [
        ("response.created", "response.created"),
        ("response.in_progress", "response.in_progress"),
        ("response.output_item.added", "response.output_item.added"),
        ("response.content_part.added", "response.content_part.added"),
        ("response.output_item.added", "response.output_item.added"),
        ("response.reasoning_summary_part.added", "response.reasoning_summary_part.added"),
        ("response.reasoning_summary_text.delta", "response.reasoning_summary_text.delta"),
        ("response.reasoning_summary_text.delta", "response.reasoning_summary_text.delta"),
        ("response.output_text.delta", "response.output_text.delta"),
        ("response.reasoning_summary_text.done", "response.reasoning_summary_text.done"),
        ("response.reasoning_summary_part.done", "response.reasoning_summary_part.done"),
        ("response.output_item.done", "response.output_item.done"),
        ("response.output_text.done", "response.output_text.done"),
        ("response.content_part.done", "response.content_part.done"),
        ("response.output_item.done", "response.output_item.done"),
        ("response.completed", "response.completed"),
    ], f"事件序列不匹配: {types}"


def test_reasoning_completed_output_order():
    """reasoning + text 混合流的 output 数组顺序：message 在前、reasoning 在后（与构建顺序一致）。"""
    events = _parse_events(_run_stream(_events_reasoning_and_text()))
    completed = [e for e in events if e["event"] == "response.completed"][-1]
    output = completed["data"]["response"]["output"]
    # 当前实现：text 先 push 到 output[0]，reasoning 后 push 到 output[1]
    assert [item["type"] for item in output] == ["message", "reasoning"], output
    assert output[0]["content"][0]["text"] == "答案"
    assert output[1]["summary"][0]["text"] == "思考中…"


def _events_tool_call_only():
    """单个 tool call 流。"""
    return [
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_golden1", "type": "function",
             "function": {"name": "get_weather", "arguments": ""}}]}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "{\"city\": \"北京\"}"}}]}}]}),
        _chat_chunk({"choices": [{"delta": {"content": ""}, "index": 0, "finish_reason": "tool_calls"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 3}}),
        b"data: [DONE]\n\n",
    ]


def test_tool_call_completed_payload():
    """tool call 流的 response.completed payload golden。"""
    events = _parse_events(_run_stream(_events_tool_call_only()))
    completed = [e for e in events if e["event"] == "response.completed"][-1]
    output = completed["data"]["response"]["output"]
    assert len(output) == 1
    fc = output[0]
    assert fc["type"] == "function_call"
    assert fc["id"] == "call_golden1"
    assert fc["call_id"] == "call_golden1"
    assert fc["name"] == "get_weather"
    assert fc["arguments"] == "{\"city\": \"北京\"}"
    # 无 _synth_id 等内部字段泄漏
    assert "_synth_id" not in fc


def test_tool_call_output_index_with_reasoning():
    """reasoning + tool call 时，tool call 的 output_index 从 2 开始。"""
    events = [
        _chat_chunk({"choices": [{"index": 0, "delta": {"reasoning_content": "r"}}]}),
        _chat_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_t1", "type": "function",
             "function": {"name": "fn", "arguments": "{}"}}]}}]}),
        _chat_chunk({"choices": [{"delta": {}, "index": 0, "finish_reason": "tool_calls"}],
                     "usage": {}}),
        b"data: [DONE]\n\n",
    ]
    parsed = _parse_events(_run_stream(events))
    added = [e for e in parsed if e["event"] == "response.output_item.added"
             and e["data"].get("item", {}).get("type") == "function_call"]
    assert len(added) == 1
    assert added[0]["data"]["output_index"] == 2, added[0]


def test_completed_is_terminal_event():
    """response.completed 是最后一个事件，之后无额外事件。"""
    events = _parse_events(_run_stream(_events_text_only()))
    assert len(events) > 0
    assert events[-1]["event"] == "response.completed", f"最后一个事件不是 response.completed: {events[-1]}"


def test_created_event_satisfies_client_schema():
    """response.created 必须带 created_at/model，否则 ZCode 严格 schema 会丢弃为 unknown_chunk。"""
    events = _parse_events(_run_stream(_events_text_only(), model="dsv4f"))
    created = [e for e in events if e["event"] == "response.created"][0]["data"]
    assert isinstance(created["response"].get("created_at"), int), created
    assert created["response"].get("model") == "dsv4f", created


def test_function_call_events_satisfy_client_schema():
    """function_call 的 added/done 事件必须带 arguments 与 status，否则 ZCode 工具调用丢失。"""
    events = _parse_events(_run_stream(_events_tool_call_only()))
    added = [e for e in events if e["event"] == "response.output_item.added"
             and e["data"].get("item", {}).get("type") == "function_call"]
    done = [e for e in events if e["event"] == "response.output_item.done"
            and e["data"].get("item", {}).get("type") == "function_call"]
    assert added, "缺少 function_call 的 output_item.added"
    assert done, "缺少 function_call 的 output_item.done"
    assert added[0]["data"]["item"].get("arguments") == "", added[0]
    assert added[0]["data"]["item"].get("status") == "in_progress", added[0]
    assert done[0]["data"]["item"].get("status") == "completed", done[0]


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
