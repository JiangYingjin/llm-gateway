"""WebSocket 传输（PROP-082/084）：连接池 + WS 帧 → JSON chunk 流（第二传输，SSE 之外）。

复刻 Pi `openai-codex-responses.ts`（2026-09-02）的 websocketSessionCache / acquireWebSocket /
parseWebSocket / decodeWebSocketData：

- **连接池**：按 (session_id, account_id) 分组（进程级共享、跨请求），双层 key 同 Pi
  （同一逻辑 session 可能经不同账号访问同一上游，连接须按账号隔离防串上下文）
- **acquire/release 判定树**：空闲复用 / busy 新开临时连接（不排队）/ 过期（55min）关 /
  socket 不可复用关；release(keep) 决定保留与否
- **生命周期**：空闲 TTL 5min（asyncio call_later 调度），最大寿命 55min
- **帧解码**：str / bytes / memoryview → UTF-8 文本 → JSON；结束判定
  response.completed / response.done / response.incomplete
- **连接持有 continuation**（增量续聊状态，由协议层读写，见 openai_responses 接入）

传输层只负责「连接管理 + 收发帧」，事件语义（chunk → 内部事件流）由协议层复用
SSE 的 `_iter_events` 同一分派逻辑。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import websockets

from .transport import TransportRequest

logger = logging.getLogger(__name__)

IDLE_TTL_SECONDS = 5 * 60        # 空闲回收（release(keep) 后调度）
MAX_AGE_SECONDS = 55 * 60        # 连接最大寿命，超过不再复用
CONNECT_TIMEOUT = 15.0           # 建连超时（对齐 Pi DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS）

_COMPLETION_TYPES = ("response.completed", "response.done", "response.incomplete")


@dataclass
class WsConnection:
    """一条 WS 连接。continuation 为增量续聊状态（协议层读写）。"""

    socket: object
    busy: bool = False
    created_at: float = field(default_factory=time.time)
    idle_timer: Optional[asyncio.TimerHandle] = None
    continuation: Optional[dict] = None


def _decode_ws_data(data) -> Optional[str]:
    """WS 帧数据 → UTF-8 文本（对齐 Pi decodeWebSocketData）。"""
    if isinstance(data, str):
        return data
    if isinstance(data, (bytes, bytearray)):
        return bytes(data).decode("utf-8", errors="replace")
    if isinstance(data, memoryview):
        return data.tobytes().decode("utf-8", errors="replace")
    return None


def _reusable(socket) -> bool:
    """socket 是否可复用（open 态）。websockets 15：state == State.OPEN。"""
    try:
        return socket.state is websockets.protocol.State.OPEN
    except Exception:  # noqa: BLE001
        return True


def _close_socket(socket, code: int = 1000, reason: str = "done") -> None:
    """同步关闭 WS 连接（websockets 15 close() 为协程，同步路径用 transport.close）。"""
    try:
        tr = getattr(socket, "transport", None)
        if tr is not None:
            tr.close()
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        res = socket.close(code, reason)
        if asyncio.iscoroutine(res):
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(res)
                else:
                    loop.run_until_complete(res)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass


class WebSocketPool:
    """进程级 WS 连接池（跨请求共享），按 (session_id, account_id) 分组。"""

    def __init__(self):
        self._pool: dict[tuple, WsConnection] = {}

    # ---- 生命周期 ----
    def _schedule_expiry(self, key: tuple, conn: WsConnection) -> None:
        if conn.idle_timer:
            conn.idle_timer.cancel()
        loop = asyncio.get_running_loop()
        conn.idle_timer = loop.call_later(IDLE_TTL_SECONDS, self._expire, key, conn)

    def _expire(self, key: tuple, conn: WsConnection) -> None:
        if conn.busy:
            return  # 忙时不回收（对齐 Pi scheduleSessionWebSocketExpiry）
        try:
            _close_socket(conn.socket, 1000, "idle_timeout")
        except Exception:  # noqa: BLE001
            pass
        if self._pool.get(key) is conn:
            del self._pool[key]

    def _close_and_remove(self, key: tuple, conn: WsConnection) -> None:
        try:
            _close_socket(conn.socket, 1000, "done")
        except Exception:  # noqa: BLE001
            pass
        if conn.idle_timer:
            conn.idle_timer.cancel()
            conn.idle_timer = None
        if self._pool.get(key) is conn:
            del self._pool[key]

    async def _connect(self, url: str, headers: dict, proxy: Optional[str]) -> object:
        return await websockets.connect(
            url, additional_headers=headers,
            open_timeout=CONNECT_TIMEOUT, max_size=None, proxy=proxy,
        )

    # ---- acquire / release ----
    async def acquire(self, url: str, headers: dict, session_id: str | None,
                      account_id: str, proxy: Optional[str] = None) -> tuple[WsConnection, bool]:
        """取连接。返回 (conn, reused)。无 session_id → 每次新建（release 直接关，不进池）。"""
        if not session_id:
            sock = await self._connect(url, headers, proxy)
            return WsConnection(socket=sock), False

        key = (session_id, account_id)
        conn = self._pool.get(key)
        if conn:
            if conn.idle_timer:
                conn.idle_timer.cancel()
                conn.idle_timer = None
            if not conn.busy and time.time() - conn.created_at >= MAX_AGE_SECONDS:
                # 过期 → 关闭删除，走新建
                self._close_and_remove(key, conn)
            elif not conn.busy and _reusable(conn.socket):
                conn.busy = True
                return conn, True
            elif conn.busy:
                # busy → 新开临时连接（不排队，Pi 行为），用完即关（不进池）
                sock = await self._connect(url, headers, proxy)
                return WsConnection(socket=sock), False
            # 不可复用 → 关闭删除，走新建
            self._close_and_remove(key, conn)

        sock = await self._connect(url, headers, proxy)
        conn = WsConnection(socket=sock, busy=True)
        self._pool[key] = conn
        return conn, False

    def release(self, session_id: str | None, account_id: str, conn: WsConnection,
                keep: bool = True) -> None:
        """归还连接。keep=False 或 socket 不可复用 → 关闭删除；否则 busy=False + 调度空闲回收。"""
        if not session_id or not keep or not _reusable(conn.socket):
            self._close_and_remove((session_id, account_id), conn)
            return
        conn.busy = False
        self._schedule_expiry((session_id, account_id), conn)

    def clear(self) -> None:
        """关闭全部连接（lifespan shutdown）。"""
        for conn in list(self._pool.values()):
            try:
                _close_socket(conn.socket, 1000, "shutdown")
            except Exception:  # noqa: BLE001
                pass
        self._pool.clear()

    def stats(self) -> dict:
        return {"connections": len(self._pool),
                "sessions": len({k[0] for k in self._pool})}


# 进程级共享连接池（跨请求；lifespan shutdown 时 clear）
WS_POOL = WebSocketPool()


@dataclass
class WebSocketSession:
    """一次请求持有的 WS 会话句柄。

    连接池仍由 ``WebSocketPool`` 管理；协议层只通过这个句柄使用连接，避免直接
    依赖池的 acquire/release 细节。
    """

    connection: WsConnection
    reused: bool

    @property
    def continuation(self) -> Optional[dict]:
        """协议层可持有的增量续聊状态，不暴露底层 socket。"""
        return self.connection.continuation

    @continuation.setter
    def continuation(self, value: Optional[dict]) -> None:
        self.connection.continuation = value


class WebSocketTransport:
    """Responses WebSocket 的请求级传输封装。

    传输层负责连接会话、请求帧发送、原始 JSON 帧流和释放；协议层负责凭证刷新、
    continuation 状态与事件语义。这样 WS 与 SSE/HTTP 一样，协议代码不再直接操作
    socket 或连接池。
    """

    def __init__(self, pool: WebSocketPool | None = None):
        self._pool = pool or WS_POOL

    async def connect(
        self,
        request_or_url: TransportRequest | str,
        headers: Optional[dict] = None,
        session_id: str | None = None,
        account_id: str = "",
        proxy: Optional[str] = None,
    ) -> WebSocketSession:
        if isinstance(request_or_url, TransportRequest):
            request = request_or_url
        else:
            if headers is None:
                raise TypeError("旧式 WS 建连调用必须提供 headers")
            request = TransportRequest(request_or_url, headers, {})
        connection, reused = await self._pool.acquire(
            request.url, request.headers, session_id, account_id, proxy,
        )
        return WebSocketSession(connection=connection, reused=reused)

    async def send(
        self,
        session: WebSocketSession,
        request_or_payload: TransportRequest | dict,
    ) -> None:
        """发送一个 Responses ``response.create`` 请求帧。"""
        payload = (
            request_or_payload.payload
            if isinstance(request_or_payload, TransportRequest)
            else request_or_payload
        )
        await session.connection.socket.send(
            json.dumps({"type": "response.create", **payload})
        )

    def stream(
        self,
        session: WebSocketSession,
        *,
        idle_timeout: Optional[float] = None,
    ) -> AsyncIterator[dict]:
        """返回当前请求的原始 JSON 事件流。"""
        return aiter_ws_json(session.connection.socket, idle_timeout=idle_timeout)

    def release(
        self,
        session_id: str | None,
        account_id: str,
        session: WebSocketSession,
        *,
        keep: bool = True,
    ) -> None:
        self._pool.release(session_id, account_id, session.connection, keep=keep)

# session 级 WS→SSE 降级集合（PROP-082 §6）：WS 首次失败后该 session 后续直接走 SSE，
# 避免反复尝试 WS。session 级记忆（不同 session 独立）。
WS_FALLBACK_SESSIONS: set[str] = set()


def is_ws_fallback(session_id: str | None) -> bool:
    return bool(session_id and session_id in WS_FALLBACK_SESSIONS)


def record_ws_fallback(session_id: str | None) -> None:
    if session_id:
        WS_FALLBACK_SESSIONS.add(session_id)


def clear_ws_fallback(session_id: str | None = None) -> None:
    if session_id:
        WS_FALLBACK_SESSIONS.discard(session_id)
    else:
        WS_FALLBACK_SESSIONS.clear()


async def aiter_ws_json(socket, idle_timeout: Optional[float] = None) -> AsyncIterator[dict]:
    """WS 帧 → JSON chunk 流（对齐 SSETransport 产出，供协议层 _iter_events 消费）。

    - 结束判定：response.completed / response.done / response.incomplete → 产出后返回
    - 空闲超时（idle_timeout）→ 抛 RuntimeError 并关连接
    - WS error / 关闭（未完成）→ 抛 ConnectionClosed / 原错误（供降级判定）
    """
    saw_completion = False
    try:
        while True:
            if idle_timeout:
                try:
                    raw = await asyncio.wait_for(socket.recv(), timeout=idle_timeout)
                except asyncio.TimeoutError:
                    try:
                        _close_socket(socket, 1000, "idle_timeout")
                    except Exception:  # noqa: BLE001
                        pass
                    raise RuntimeError(f"WebSocket idle timeout after {idle_timeout}s")
            else:
                raw = await socket.recv()
            text = _decode_ws_data(raw)
            if text is None:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Invalid WebSocket JSON: {e}") from e
            typ = parsed.get("type", "")
            if typ in _COMPLETION_TYPES:
                saw_completion = True
            yield parsed
            if saw_completion:
                return
    except websockets.ConnectionClosed:
        if saw_completion:
            return
        raise
