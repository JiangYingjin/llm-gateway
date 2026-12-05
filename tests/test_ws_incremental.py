#!/usr/bin/env python3
"""增量续聊纯函数单测（PROP-084 Step C-3）：_get_input_delta / _build_cached_body。

复刻 Pi getCachedWebSocketInputDelta 语义：
- body 除 input/previous_response_id 外相等 + input 以前缀扩展 → 返回增量
- 失配（instructions 变 / input 非前缀扩展 / 无 continuation）→ 回退全量
"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.openai_responses import (
    _build_cached_body, _get_input_delta, _output_to_input_items,
)


def _base_body(input_items=None, **extra):
    body = {"model": "gpt-5.6-luna", "stream": True, "input": input_items or [],
            "store": False, "instructions": "You are a helpful assistant."}
    body.update(extra)
    return body


def test_match_simple_extension():
    """同参数 + input 前缀扩展 → 增量 + previous_response_id。"""
    r1 = _base_body([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}])
    r2 = _base_body([
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "B"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]},
    ])
    cont = {"last_request_body": r1, "last_response_id": "resp_1",
            "last_response_items": [{"type": "message", "role": "assistant",
                                     "content": [{"type": "output_text", "text": "B"}]}]}
    conn = type("C", (), {"continuation": cont})()
    delta = _get_input_delta(r2, cont)
    assert delta == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]}], delta
    out = _build_cached_body(conn, r2)
    assert out["previous_response_id"] == "resp_1"
    assert out["input"] == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]}]


def test_mismatch_instructions_returns_full():
    """instructions 变化 → 无增量，回退全量。"""
    r1 = _base_body([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}])
    r2 = _base_body(
        [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]},
         {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]}],
        instructions="Different instructions")
    cont = {"last_request_body": r1, "last_response_id": "resp_1", "last_response_items": []}
    assert _get_input_delta(r2, cont) is None


def test_mismatch_non_prefix_input():
    """input 非前缀扩展（中间内容变了）→ 无增量。"""
    r1 = _base_body([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}])
    r2 = _base_body([
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "CHANGED"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "C"}]},
    ])
    cont = {"last_request_body": r1, "last_response_id": "resp_1",
            "last_response_items": [{"type": "message", "role": "assistant",
                                     "content": [{"type": "output_text", "text": "B"}]}]}
    assert _get_input_delta(r2, cont) is None


def test_short_input_returns_none():
    """当前 input 短于 baseline → None。"""
    r1 = _base_body([
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "B"}]},
    ])
    r2 = _base_body([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}])
    cont = {"last_request_body": r1, "last_response_id": "resp_1", "last_response_items": []}
    assert _get_input_delta(r2, cont) is None


def test_no_continuation_returns_full():
    """无 continuation → 全量。"""
    body = _base_body([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}])
    conn = type("C", (), {"continuation": None})()
    assert _build_cached_body(conn, body) is body


def test_output_to_input_items():
    """输出转 items：text → assistant message；tool_calls → function_call。"""
    items = _output_to_input_items(
        "Hello",
        [{"index": 0, "id": "call_1", "function": {"name": "f", "arguments": '{"a":1}'}}],
        "thinking...")
    assert items[0] == {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking..."}]}
    assert items[1] == {"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello"}]}
    assert items[2] == {"type": "function_call", "call_id": "call_1", "name": "f",
                        "arguments": '{"a":1}'}


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
