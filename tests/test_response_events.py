#!/usr/bin/env python3
"""response.py 事件流组装测试（PROP-083 P2a）：验证 stream_async 消费事件流 → OpenAI SSE delta。

覆盖 text/reasoning/tool_call_delta/tool_call_end/image/generation_id/usage 的组装，
并对照旧三元组语义（同内容的 SSE 序列关键字段一致）。用法: python3 tests/test_response_events.py
"""
import asyncio
import json
import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.events import Event, EventKind
from gateway.response import ChatResponse


async def collect_sse(events):
    """喂事件流给 stream_async，收集 SSE 输出行（data: JSON）。"""
    async def ev_iter():
        for e in events:
            yield e
    resp = ChatResponse().stream_async(ev_iter())
    body = []
    async for chunk in resp.body_iterator:
        body.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    return body


def parse_sse(body):
    """解析 SSE 行 → delta 事件列表。"""
    out = []
    for line in body:
        if line.startswith("data: "):
            data = line[6:].strip()
            if data == "[DONE]":
                out.append("DONE")
            else:
                out.append(json.loads(data))
    return out


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"断言失败: {name}")


def main():
    usage = {"prompt_tokens": 5, "completion_tokens": 3}
    events = [
        Event(EventKind.TEXT_DELTA, "你好"),
        Event(EventKind.REASONING_DELTA, "思考"),
        Event(EventKind.TOOL_CALL_START, {"index": 0, "id": "c1", "name": "get_weather"}, usage),
        Event(EventKind.TOOL_CALL_DELTA, {"index": 0, "id": "c1", "function": {"arguments": "{\"city\":"}}, usage),
        Event(EventKind.TOOL_CALL_DELTA, {"index": 0, "id": "c1", "function": {"arguments": "\"北京\"}"}}, usage),
        Event(EventKind.TOOL_CALL_END, {"index": 0, "id": "c1", "function": {"name": "get_weather", "arguments": "{\"city\":\"北京\"}"}}, usage),
        Event(EventKind.IMAGE_PART, {"url": "data:image/png;base64,x"}, usage),
        Event(EventKind.GENERATION_ID, "resp_1", usage),
        Event(EventKind.TEXT_DELTA, "", usage),
        Event(EventKind.USAGE, usage),
        Event(EventKind.DONE, None, usage),
    ]
    body = asyncio.run(collect_sse(events))
    evs = parse_sse(body)

    # content / reasoning
    check("content delta", evs[0]["choices"][0]["delta"].get("content") == "你好", str(evs[0]))
    check("reasoning 双字段", evs[1]["choices"][0]["delta"].get("reasoning_content") == "思考"
          and evs[1]["choices"][0]["delta"].get("reasoning") == "思考")

    # tool_call_delta 首帧（TOOL_CALL_START 经 gen 不 yield，此处直接喂 START 应被忽略→跳过；
    # 但为兼容，response 对 START 无分支→continue。检查后续 DELTA 帧）
    # 找到 tool_call_delta 帧（index 1/2/3 中除 reasoning 外）
    tc_deltas = [e for e in evs if isinstance(e, dict) and e["choices"][0]["delta"].get("tool_calls")]
    check("tool_call_delta 帧", len(tc_deltas) >= 2 and tc_deltas[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"city":', str(tc_deltas[0])[:100])

    # tool_call_end 组装为 tool_calls 帧
    tc_end = [e for e in evs if isinstance(e, dict) and "tool_calls" in e["choices"][0]["delta"] and e["choices"][0]["delta"]["tool_calls"] and "arguments" in e["choices"][0]["delta"]["tool_calls"][0].get("function", {}) and "北京" in e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]]
    check("tool_call_end 完整", bool(tc_end), str(tc_end[:1])[:120])

    # images
    img_evs = [e for e in evs if isinstance(e, dict) and e["choices"][0]["delta"].get("images")]
    check("images 帧", bool(img_evs) and img_evs[0]["choices"][0]["delta"]["images"] == [{"url": "data:image/png;base64,x"}], str(img_evs[:1])[:100])

    # usage 挂在后续帧
    usage_frames = [e for e in evs if isinstance(e, dict) and e.get("usage")]
    check("usage 挂帧", bool(usage_frames) and usage_frames[0]["usage"]["completion_tokens"] == 3)

    # 结束帧 finish_reason=tool_calls（因有 tool_call）+ generation_id
    last = evs[-2]  # DONE 前一个
    check("finish_reason=tool_calls", last["choices"][0]["finish_reason"] == "tool_calls", str(last))
    check("generation_id 挂结束帧", last.get("generation_id") == "resp_1", str(last))
    check("DONE", evs[-1] == "DONE")

    # 纯文本场景（无工具调用）finish_reason=stop
    body2 = asyncio.run(collect_sse([
        Event(EventKind.TEXT_DELTA, "hi"),
        Event(EventKind.DONE, None, None),
    ]))
    evs2 = parse_sse(body2)
    check("纯文本 finish_reason=stop", evs2[-2]["choices"][0]["finish_reason"] == "stop")

    print("\n✅ response.py 事件流组装全部通过")


if __name__ == "__main__":
    main()
