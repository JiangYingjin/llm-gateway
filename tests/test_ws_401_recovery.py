#!/usr/bin/env python3
"""Codex WS 建连 401 token_expired 自动恢复单测（2026-09-03）。

模拟：WS_POOL.acquire 首次抛 401（InvalidStatus 语义）→ 协议层应调用
auth_provider.force_refresh() 覆盖进程缓存 → 用新 auth 头重试 acquire 成功 → 正常产出事件。
"""
import asyncio
import json
import sys
import types

sys.path.insert(0, "/opt/llm-gateway")

import gateway.providers.openai_responses as ors  # noqa: E402
from gateway.events import Event, EventKind  # noqa: E402


class _FakeConn:
    """一次 send + 一次 response.completed 帧 → 正常收尾（DONE）。"""

    def __init__(self):
        self.socket = types.SimpleNamespace()
        self.continuation = None
        body = json.dumps({"type": "response.completed",
                           "response": {"id": "resp_x", "usage": {"input_tokens": 1, "output_tokens": 1}}})
        self.socket.send = self._send
        self.socket.recv = self._recv
        self.sent = []
        self._body = body

    async def _send(self, data):
        self.sent.append(data)

    async def _recv(self):
        return self._body


class _FakePool:
    """首调抛 401，force_refresh 后二调成功。"""

    def __init__(self):
        self.calls = 0
        self.acquired_headers = []

    async def acquire(self, url, headers, session_id, account_id, proxy):
        self.calls += 1
        self.acquired_headers.append(headers)
        if self.calls == 1:
            err = RuntimeError("server rejected WebSocket connection: HTTP 401")
            err.status_code = 401
            raise err
        return _FakeConn(), True

    def release(self, session_id, account_id, conn, keep=True):
        pass


class _FakeProvider:
    """静态 provider 语义 + 记录 force_refresh 调用；auth_headers 二次返回新 token。"""

    def __init__(self):
        self.forced = 0
        self.headers = {"Authorization": "Bearer acc_old", "chatgpt-account-id": "acct_1", "originator": "pi"}

    def auth_headers(self, config):
        return self.headers

    def force_refresh(self):
        self.forced += 1
        self.headers = {"Authorization": "Bearer acc_new", "chatgpt-account-id": "acct_1", "originator": "pi"}
        return "acc_new"


class _Ctx:
    def __init__(self):
        self.messages = [{"role": "user", "content": "hi"}]
        self.tools = []
        self.tool_choice = "auto"
        self.session = "sess_test_401"


def _run():
    # 备份并替换 WS_POOL / build_credential_provider
    orig_pool = ors.WS_POOL
    orig_bcp = ors.build_credential_provider
    pool = _FakePool()
    prov = _FakeProvider()
    ors.WS_POOL = pool
    ors.build_credential_provider = lambda config: prov
    try:
        ors.record_ws_fallback.clear() if hasattr(ors.record_ws_fallback, "clear") else None
        proto = ors.OpenAIResponsesProtocol(_Ctx())
        events = []
        async def collect():
            cfg = {"channel": "codex", "model_name": "gpt-5.6-luna",
                   "oauth_provider": "openai-codex", "transport": "auto",
                   "base_url": "https://chatgpt.com/backend-api", "proxy": "",
                   "reasoning": {"effort": "medium"}, "path": "/codex/responses"}
            async for ev in proto.generate(cfg):
                events.append(ev)
        asyncio.run(collect())
        return pool, prov, events
    finally:
        ors.WS_POOL = orig_pool
        ors.build_credential_provider = orig_bcp


def test_ws_401_auto_refresh_retry():
    pool, prov, events = _run()
    assert pool.calls == 2, f"应重试一次，实际 acquire {pool.calls} 次"
    assert prov.forced == 1, "应强制刷新一次"
    auth2 = pool.acquired_headers[1].get("Authorization")
    assert auth2 == "Bearer acc_new", f"重试应带新 token，实际 {auth2}"
    assert not any(ev.kind is EventKind.UPSTREAM_ERROR for ev in events), \
        f"401 恢复成功不应产出错误事件，实际 {[str(e.payload) for e in events if e.kind is EventKind.UPSTREAM_ERROR]}"
    assert any(ev.kind is EventKind.DONE for ev in events), "应正常完成（DONE）"
    print("PASS test_ws_401_auto_refresh_retry")


def _run_fail_after_refresh():
    """force_refresh 后重试仍 401 → 产出 UPSTREAM_ERROR 而非崩溃。"""
    orig_pool = ors.WS_POOL
    orig_bcp = ors.build_credential_provider

    class _Always401Pool(_FakePool):
        async def acquire(self, url, headers, session_id, account_id, proxy):
            self.calls += 1
            err = RuntimeError("server rejected WebSocket connection: HTTP 401")
            err.status_code = 401
            raise err

    pool = _Always401Pool()
    prov = _FakeProvider()
    ors.WS_POOL = pool
    ors.build_credential_provider = lambda config: prov
    try:
        proto = ors.OpenAIResponsesProtocol(_Ctx())
        events = []

        async def collect():
            cfg = {"channel": "codex", "model_name": "gpt-5.6-luna",
                   "oauth_provider": "openai-codex", "transport": "auto",
                   "base_url": "https://chatgpt.com/backend-api", "proxy": "",
                   "reasoning": {"effort": "medium"}, "path": "/codex/responses"}
            async for ev in proto.generate(cfg):
                events.append(ev)
        asyncio.run(collect())
        return pool, prov, events
    finally:
        ors.WS_POOL = orig_pool
        ors.build_credential_provider = orig_bcp


def test_ws_401_still_fails_after_refresh():
    pool, prov, events = _run_fail_after_refresh()
    assert pool.calls == 2
    assert prov.forced == 1
    assert any(ev.kind is EventKind.UPSTREAM_ERROR for ev in events), "重试仍 401 应报错"
    msg = " ".join(str(ev.payload) for ev in events)
    assert "401" in msg or "建连失败" in msg
    print("PASS test_ws_401_still_fails_after_refresh")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
