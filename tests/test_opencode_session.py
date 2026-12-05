#!/usr/bin/env python3
"""OpenCode Go x-opencode-session header 测试（仅 opencode 通道）。

验证：opencode 通道请求带 x-opencode-session（优先 ctx.session，回退首条 user 消息稳定哈希）；
其它通道不受影响。用法: python3 tests/test_opencode_session.py
"""
import asyncio
import sys

import pytest

pytest.skip("2026-11-19 oc 通道全量停用，x-opencode-session 逻辑已移除", allow_module_level=True)

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gateway.providers.openai_chat as oc_mod
from gateway.providers.openai_chat import OpenAIChatProtocol
from gateway.providers.context import ProtocolContext


def _capture_transport(seen):
    async def fake_stream(self, request, *, on_raw_chunk=None):
        seen.append((request.url, dict(request.headers)))
        yield {}
    return fake_stream


def _run(ctx, cfg):
    seen = []
    original = oc_mod.SSETransport.stream
    oc_mod.SSETransport.stream = _capture_transport(seen)
    try:
        async def _main():
            async for _ in OpenAIChatProtocol(ctx).generate(cfg):
                pass
        asyncio.run(_main())
    finally:
        oc_mod.SSETransport.stream = original
    return seen[0] if seen else (None, {})


def _opencode_cfg():
    return {"model_name": "deepseek-v4-flash",
            "channel": {"base_url": OPENCODE_BASE_URL, "api_key": "dummy", "proxy": ""}}


def _ctx(messages, session):
    return ProtocolContext(messages=messages, tools=[], tool_choice="auto", session=session)


def test_session_header_used():
    ctx = _ctx([{"role": "user", "content": "hi"}], "sess_abc")
    url, headers = _run(ctx, _opencode_cfg())
    assert url.startswith(OPENCODE_BASE_URL), url
    assert headers.get("x-opencode-session") == "sess_abc", headers
    print("PASS test_session_header_used")


def test_session_header_fallback_hash_stable():
    msgs = [{"role": "user", "content": "帮我写一个快排"}]
    ctx1 = _ctx(msgs, None)
    ctx2 = _ctx(msgs, None)
    _, h1 = _run(ctx1, _opencode_cfg())
    _, h2 = _run(ctx2, _opencode_cfg())
    assert h1.get("x-opencode-session"), h1
    assert h1["x-opencode-session"] == h2["x-opencode-session"], (h1, h2)
    print("PASS test_session_header_fallback_hash_stable")


def test_non_opencode_no_header():
    ctx = _ctx([{"role": "user", "content": "hi"}], "sess_abc")
    cfg = {"model_name": "gpt-5.6-luna",
           "channel": {"base_url": "https://openrouter.ai/api/v1", "api_key": "dummy", "proxy": ""}}
    _, headers = _run(ctx, cfg)
    assert "x-opencode-session" not in headers, headers
    print("PASS test_non_opencode_no_header")


if __name__ == "__main__":
    test_session_header_used()
    test_session_header_fallback_hash_stable()
    test_non_opencode_no_header()
    print("\n✅ 全部 opencode session 断言通过")
