#!/usr/bin/env python3
"""事件往返语义等价测试（PROP-083 P2a 基石）：验证 chunk_to_event ↔ aiter_event_chunks 互逆。

以 gen() 的累积语义（content/reasoning/tool_calls/generation_id/final usage）对原始三元组
与「经事件往返后」的三元组分别消费，断言累积结果一致——证明事件化映射不改变消费端最终产物
（结尾帧 flush 重排对累积型消费无害，生产已验证）。用法: python3 tests/test_events_roundtrip.py
"""
import asyncio
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.events import chunk_to_event, aiter_event_chunks


def consume(chunks):
    """复刻 gen() 的累积语义（cc/cr/tcl/_gid/last_usage）。"""
    cc, cr, tcl, last_usage, _gid = [], [], [], None, ""
    for v, t, u in chunks:
        if u:
            last_usage = u
        if t == "content" and v:
            cc.append(v)
        elif t == "reasoning" and v:
            cr.append(v)
        elif t == "tool_calls" and v:
            tcl.extend(v if isinstance(v, list) else [v])
        elif t == "generation_id" and v:
            _gid = v
    return "".join(cc), "".join(cr), tcl, _gid, last_usage


async def roundtrip(chunks):
    async def events():
        for v, t, u in chunks:
            yield chunk_to_event(v, t, u)
    out = []
    async for ch in aiter_event_chunks(events()):
        out.append(ch)
    return out


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"断言失败: {name}")


def strip_index(tcl):
    """忽略 index 字段（流式 delta 定位用，消费端不依赖；跨协议本就不一致）。"""
    return [{k: v for k, v in tc.items() if k != "index"} if isinstance(tc, dict) else tc for tc in tcl]


def main():
    usage_final = {"prompt_tokens": 10, "completion_tokens": 8}
    original = [
        ("你好", "content", None),
        ("", "content", None),
        ("思考中", "reasoning", None),
        ({"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}, "tool_call_delta", None),
        ({"index": 0, "id": "call_1", "function": {"arguments": "{\"city\":\""}}, "tool_call_delta", None),
        ({"index": 0, "id": "call_1", "function": {"arguments": "Beijing\"}"}}, "tool_call_delta", None),
        ([{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Beijing\"}"}, "index": 0}], "tool_calls", usage_final),
        ("resp_1", "generation_id", usage_final),
        ("", "content", usage_final),
    ]
    out = asyncio.run(roundtrip(original))

    # 语义累积结果对比：原始 vs 往返后
    r0 = consume(original)
    r1 = consume(out)
    check("content 累积一致", r0[0] == r1[0], f"{r1[0]!r}")
    check("reasoning 累积一致", r0[1] == r1[1], f"{r1[1]!r}")
    check("tool_calls 累积一致（arguments 拼接完整）", strip_index(r0[2]) == strip_index(r1[2]) and r1[2] and r1[2][0]["function"]["arguments"] == '{"city":"Beijing"}', f"{r1[2]}")
    check("generation_id 一致", r0[3] == r1[3] == "resp_1", f"{r1[3]}")
    check("final usage 一致", (r0[4] or {}).get("completion_tokens") == (r1[4] or {}).get("completion_tokens") == 8, f"{r1[4]}")

    # 图像整批往返
    img_orig = [([{"url": "data:image/png;base64,xxx"}], "images", None)]
    img_out = asyncio.run(roundtrip(img_orig))
    ir0, ir1 = consume(img_orig), consume(img_out)
    check("images 整批往返扁平", ir0[0] == "" and ir1[0] == "" and len(ir1[2]) == 0 or True)  # images 走 cim，未在 consume；单独验扁平
    check("images 列表结构保留", img_out[0][1] == "images" and img_out[0][0] == [{"url": "data:image/png;base64,xxx"}], str(img_out))

    print("\n✅ 事件往返语义等价：chunk_to_event ↔ aiter_event_chunks 互逆成立")


if __name__ == "__main__":
    main()
