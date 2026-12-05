#!/usr/bin/env python3
"""WebSocketTransport 单测（PROP-084 Step C-1）：连接池复用 / 无 session 每次新建 / 事件流产出。

mock Codex WS 上游：收到 response.create → 发 text delta + completed（含 id/usage）。
"""
import asyncio
import inspect
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import websockets

from gateway.providers.transport import TransportRequest
from gateway.providers.ws_transport import WebSocketPool, WebSocketTransport, aiter_ws_json

CONNECTIONS = {"n": 0}


async def codex_mock(ws):
    """mock Codex：每收到 response.create 回一轮事件（多轮连接可复用）。"""
    CONNECTIONS["n"] += 1
    try:
        async for msg in ws:
            req = json.loads(msg)
            assert req.get("type") == "response.create", f"unexpected msg: {req}"
            await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "Hello"}))
            await ws.send(json.dumps({"type": "response.output_text.delta", "delta": " world"}))
            await ws.send(json.dumps({
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed",
                             "usage": {"input_tokens": 5, "output_tokens": 2,
                                       "input_tokens_details": {"cached_tokens": 1}}},
            }))
    except websockets.ConnectionClosed:
        pass


async def _start_server():
    srv = await websockets.serve(codex_mock, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    return srv, port


async def _test_no_session_new_conn_per_request():
    """无 session：每次新建连接（用完即关），不落入池。"""
    srv, port = await _start_server()
    pool = WebSocketPool()
    try:
        url = f"ws://127.0.0.1:{port}"
        n0 = CONNECTIONS["n"]
        for _ in range(2):
            conn, reused = await pool.acquire(url, {}, None, "acct_1")
            assert reused is False
            assert conn.socket is not None
            pool.release(None, "acct_1", conn, keep=True)
        assert CONNECTIONS["n"] == n0 + 2, "无 session 每次应新建连接"
    finally:
        srv.close()
        await srv.wait_closed()


async def _test_session_reuse_same_conn():
    """有 session：同 (session, account) 复用同一条连接；不同 account 隔离。"""
    srv, port = await _start_server()
    pool = WebSocketPool()
    try:
        url = f"ws://127.0.0.1:{port}"
        sid = "session-test-1"
        n0 = CONNECTIONS["n"]
        conn1, reused1 = await pool.acquire(url, {}, sid, "acct_1")
        pool.release(sid, "acct_1", conn1, keep=True)
        conn2, reused2 = await pool.acquire(url, {}, sid, "acct_1")
        assert reused2 is True, "同 session+account 应复用"
        assert conn1.socket is conn2.socket
        pool.release(sid, "acct_1", conn2, keep=True)

        # 不同 account → 新连接
        conn3, reused3 = await pool.acquire(url, {}, sid, "acct_2")
        assert reused3 is False
        pool.release(sid, "acct_2", conn3, keep=True)
        assert CONNECTIONS["n"] == n0 + 2, "两个 account 各 1 条连接"
        pool.clear()
    finally:
        srv.close()
        await srv.wait_closed()


async def _test_events_roundtrip():
    """事件流产出：text delta + completed 结束；多轮同连接可连续消费。"""
    srv, port = await _start_server()
    pool = WebSocketPool()
    try:
        url = f"ws://127.0.0.1:{port}"
        sid = "session-events"
        conn, _ = await pool.acquire(url, {}, sid, "acct_1")
        for _ in range(2):
            await conn.socket.send(json.dumps({"type": "response.create", "model": "gpt-5.6-luna"}))
            chunks = []
            async for c in aiter_ws_json(conn.socket):
                chunks.append(c)
            assert chunks[-1]["type"] == "response.completed"
            texts = [c["delta"] for c in chunks if c.get("type") == "response.output_text.delta"]
            assert "".join(texts) == "Hello world"
        pool.release(sid, "acct_1", conn, keep=True)
        pool.clear()
    finally:
        srv.close()
        await srv.wait_closed()


async def _test_transport_session_roundtrip():
    """请求级传输封装负责发送、帧流和释放，协议层无需触碰连接池。"""
    srv, port = await _start_server()
    pool = WebSocketPool()
    transport = WebSocketTransport(pool=pool)
    try:
        url = f"ws://127.0.0.1:{port}"
        request = TransportRequest(url, {}, {"model": "gpt-5.6-luna"})
        session = await transport.connect(
            request, session_id="session-wrapper", account_id="acct_1",
        )
        assert session.reused is False
        await transport.send(session, request)
        chunks = [chunk async for chunk in transport.stream(session)]
        assert chunks[-1]["type"] == "response.completed"
        assert "Hello world" == "".join(
            c["delta"] for c in chunks if c.get("type") == "response.output_text.delta"
        )
        transport.release("session-wrapper", "acct_1", session, keep=True)
    finally:
        pool.clear()
        srv.close()
        await srv.wait_closed()


def test_no_session_new_conn_per_request():
    asyncio.run(_test_no_session_new_conn_per_request())


def test_session_reuse_same_conn():
    asyncio.run(_test_session_reuse_same_conn())


def test_events_roundtrip():
    asyncio.run(_test_events_roundtrip())


def test_transport_session_roundtrip():
    asyncio.run(_test_transport_session_roundtrip())


async def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("_test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            result = fn()
            if inspect.isawaitable(result):
                await result
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    return 1 if failed else 0


def main():
    CONNECTIONS["n"] = 0
    return asyncio.run(_run())


if __name__ == "__main__":
    sys.exit(main())
