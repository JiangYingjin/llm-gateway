#!/usr/bin/env python3
"""验证 2026-09-14 修复：不完整 tool_calls / tool 消息序列归一化。

背景：agent 在工具执行途中被中断时，客户端历史会留下「assistant 带 tool_calls、
但缺少部分对应 tool 结果」的残局。OpenAI 兼容上游严格要求每个 tool_call_id 都有
紧跟的 tool 结果，否则 400（insufficient tool messages / No tool output found），
网关因此对所有叶子连环 failover。本测试覆盖：

- 缺失 tool 结果 → 补中断占位结果；
- 完整序列 → 保持零改动；
- 孤立 tool 结果 → 降级为 user 文本；
- 多个 tool_call 部分缺失 → 仅补缺失项；
- 幂等（重复清洗不再变化）；
- 与 build_openai_compatible_messages / build_responses_input 的联动。

用法: python3 test_tool_call_sanitize.py
"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import (  # noqa: E402
    sanitize_tool_messages,
    build_openai_compatible_messages,
    build_responses_input,
    _INTERRUPTED_TOOL_RESULT,
)


def _assistant_with_calls(*call_ids):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": f"tool_{i}", "arguments": "{}"}}
            for i, cid in enumerate(call_ids)
        ],
    }


def _openai_tool_call_validator(messages):
    """模拟 OpenAI 服务端校验：assistant 的每个 tool_call 都须有紧跟的 tool 结果。"""
    pending = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            if pending:
                raise AssertionError(f"insufficient tool messages: {pending}")
            for tc in msg.get("tool_calls") or []:
                pending.add(tc.get("id"))
        elif role == "tool":
            cid = msg.get("tool_call_id")
            if cid not in pending:
                raise AssertionError(f"orphan tool result: {cid}")
            pending.discard(cid)
        else:
            if pending:
                raise AssertionError(f"interrupted by non-tool message: {pending}")
    if pending:
        raise AssertionError(f"dangling tool calls at end: {pending}")


def test_missing_result_synthesized():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a", "call_b"),
            {"role": "tool", "tool_call_id": "call_a", "name": "tool_0", "content": "ok"}]
    out = sanitize_tool_messages(msgs)
    _openai_tool_call_validator(out)
    synthetics = [m for m in out if m.get("content") == _INTERRUPTED_TOOL_RESULT]
    assert len(synthetics) == 1, out
    assert synthetics[0]["tool_call_id"] == "call_b"
    assert synthetics[0]["name"] == "tool_1"


def test_complete_sequence_untouched():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a"),
            {"role": "tool", "tool_call_id": "call_a", "content": "ok"}]
    out = sanitize_tool_messages(msgs)
    assert out == msgs, out


def test_orphan_tool_result_demoted():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_ghost", "content": "stale"}]
    out = sanitize_tool_messages(msgs)
    assert out[0]["role"] == "user"
    assert out[1]["role"] == "user" and "stale" in out[1]["content"], out
    assert all(m["role"] != "tool" for m in out)


def test_partial_missing_only_fills_gap():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a", "call_b", "call_c"),
            {"role": "tool", "tool_call_id": "call_b", "content": "b"}]
    out = sanitize_tool_messages(msgs)
    _openai_tool_call_validator(out)
    filled = {m["tool_call_id"] for m in out
              if m.get("role") == "tool" and m.get("content") == _INTERRUPTED_TOOL_RESULT}
    assert filled == {"call_a", "call_c"}, out


def test_idempotent():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a"),
            {"role": "tool", "tool_call_id": "call_ghost", "content": "x"}]
    once = sanitize_tool_messages(msgs)
    twice = sanitize_tool_messages(once)
    assert once == twice, (once, twice)


def test_empty_and_no_assistant():
    assert sanitize_tool_messages([]) == []
    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert sanitize_tool_messages(plain) == plain


def test_chat_builder_after_sanitize_no_dangling_calls():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a", "call_b")]
    payload = build_openai_compatible_messages(sanitize_tool_messages(msgs))
    ids = {m["tool_call_id"] for m in payload if m["role"] == "tool"}
    assert ids == {"call_a", "call_b"}, payload


def test_responses_builder_after_sanitize_pairs_calls():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a", "call_b"),
            {"role": "tool", "tool_call_id": "call_a", "content": "ok"}]
    items = build_responses_input(sanitize_tool_messages(msgs))
    calls = {i["call_id"] for i in items if i["type"] == "function_call"}
    outputs = {i["call_id"] for i in items if i["type"] == "function_call_output"}
    assert calls == outputs == {"call_a", "call_b"}, items
    # 每个 function_call_output 必须晚于其对应的 function_call
    call_pos = {i["call_id"]: idx for idx, i in enumerate(items) if i["type"] == "function_call"}
    for idx, i in enumerate(items):
        if i["type"] == "function_call_output":
            assert idx > call_pos[i["call_id"]], items


def test_non_adjacent_results_moved_adjacent():
    """tool 结果在历史后段（中间隔了别的 assistant）→ 就近重排，满足「紧跟」要求。

    复现 2026-09-14 真实现象：客户端把流式 tool_calls 拆成多个 assistant 消息
    （每个带一个 tool_call），随后集中返回 tool 结果；上游报 insufficient/no output。
    """
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a"),
            _assistant_with_calls("call_b"),
            {"role": "tool", "tool_call_id": "call_a", "content": "A"},
            {"role": "tool", "tool_call_id": "call_b", "content": "B"}]
    out = sanitize_tool_messages(msgs)
    _openai_tool_call_validator(out)
    roles = [(m.get("role"), m.get("tool_call_id")) for m in out]
    assert roles == [("user", None), ("assistant", None), ("tool", "call_a"),
                     ("assistant", None), ("tool", "call_b")], roles
    assert out[2]["content"] == "A" and out[4]["content"] == "B", out


def test_result_after_user_message_moved_adjacent():
    msgs = [{"role": "user", "content": "hi"},
            _assistant_with_calls("call_a"),
            {"role": "user", "content": "打断"},
            {"role": "tool", "tool_call_id": "call_a", "content": "A"}]
    out = sanitize_tool_messages(msgs)
    _openai_tool_call_validator(out)
    assert out[2]["role"] == "tool" and out[2]["tool_call_id"] == "call_a", out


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
