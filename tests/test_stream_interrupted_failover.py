#!/usr/bin/env python3
"""StreamInterrupted 不得被兜底分支吞成 200 文本提示。

背景（2026-12-04）：base.aiter_sse_json 把 httpx.RemoteProtocolError/ReadError 包装成
StreamInterrupted，但 openai_chat 的 except 元组只列 httpx 异常，导致流中断漏到
`except Exception`：给客户端塞一句「流式响应被远程中断」后正常结束（HTTP 200），
executor 既不会 failover，reqlog 也记 ok。修复后约定：

- 未输出任何内容 → 直接冒出 StreamInterrupted，由 executor 自动 failover 下一候选；
- 已输出 → 先给客户端「请重试」提示，再冒出，由 executor 记 error（不再假装成功）。

用法: python3 tests/test_stream_interrupted_failover.py
"""
import asyncio
import sys
import types

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.events import EventKind
from gateway.providers.base import StreamInterrupted
from gateway.providers import openai_chat as oc

FAILED = []


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


CTX = types.SimpleNamespace(
    messages=[{"role": "user", "content": "hi"}], tools=None, tool_choice=None,
    attribution_headers=None, session=None,
)
CFG = {
    "model_name": "deepseek/deepseek-v4.1-flash-1017", "channel": "openrouter",
    "base_url": "https://openrouter.ai/api/v1", "api_key": "test", "proxy": "",
}
CHUNK = {"id": "gen-1", "choices": [{"delta": {"content": "hello"}}]}


class FakeTransport:
    def __init__(self, chunks, exc):
        self.chunks = chunks
        self.exc = exc

    async def stream(self, request, on_raw_chunk=None):
        for c in self.chunks:
            if on_raw_chunk:
                on_raw_chunk(c)
            yield c
        raise self.exc


def run_case(chunks):
    async def go():
        proto = oc.OpenAIChatProtocol(CTX)
        events, exc = [], None
        try:
            async for ev in proto.generate(dict(CFG)):
                events.append(ev)
        except Exception as e:  # noqa: BLE001
            exc = e
        return events, exc

    orig = oc.SSETransport
    oc.SSETransport = lambda **kw: FakeTransport(chunks, StreamInterrupted(
        "peer closed connection without sending complete message body"))
    try:
        return asyncio.run(go())
    finally:
        oc.SSETransport = orig


print("=== 未输出就中断 → 冒出异常（executor 可 failover） ===")
events, exc = run_case([])
check("抛出 StreamInterrupted", isinstance(exc, StreamInterrupted), repr(exc))
check("没有伪造中断文本", not any(
    e.kind is EventKind.TEXT_DELTA and "中断" in str(e.payload or "") for e in events))

print("=== 已输出后中断 → 保留提示 + 冒出异常（记 error） ===")
events, exc = run_case([CHUNK])
check("抛出 StreamInterrupted", isinstance(exc, StreamInterrupted), repr(exc))
texts = [str(e.payload) for e in events if e.kind is EventKind.TEXT_DELTA]
check("先输出上游内容", "hello" in texts, str(texts))
check("再输出重试提示", any("请重试" in t for t in texts), str(texts))

if FAILED:
    print(f"\n❌ {len(FAILED)} 项失败: {FAILED}")
    sys.exit(1)
print("\n✅ 全部通过")