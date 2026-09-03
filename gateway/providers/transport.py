"""传输层（PROP-083 P3）：SSE/WS/HTTP 统一传输抽象。

Transport 只负责「字节/帧 → 内部事件流」前的网络传输：建连、连接重试、状态检查、
SSE chunk 流、TTFT、关流；协议层只做 payload 构造与 chunk 解析（协议语义）。

- SSETransport：httpx 流式 + SSE chunk 产出（当前唯一实现，从 openai_chat/openai_responses 抽出）
- WebSocketTransport：PROP-082（连接池 + previous_response_id 增量续聊）作为第二成员（预留接口）

设计：协议×传输可组合（openai-responses×SSE / openai-responses×WS / openai-chat×SSE ...）。
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, Callable, Optional

import httpx

from ..http_client import get_client
from .base import aiter_sse_json

logger = logging.getLogger(__name__)

_UPSTREAM_CONNECT_RETRIES = 2
_UPSTREAM_RETRY_BACKOFF = 0.5
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)


class UpstreamHTTPError(Exception):
    """上游 HTTP 非 200。携带 status 与原始 body，供协议层转 UPSTREAM_ERROR。"""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class SSETransport:
    """SSE 传输：建连（连接重试）→ 状态检查 → SSE chunk 流 → 关流。

    provider 调用 stream(url, headers, payload) 获得 JSON chunk 流；
    非 200 抛 UpstreamHTTPError；连接/流错误由调用方按 httpx 连接错误 / StreamInterrupted 处理。
    TTFT（首事件前超时）属协议语义，由需要它的 provider 自行 wrap（如 openai_responses）。
    """

    def __init__(
        self,
        *,
        proxy: Optional[str] = None,       # ""=直连；None=默认走 CLASH（由 provider 决定传值）
        timeout: httpx.Timeout = _UPSTREAM_TIMEOUT,
        connect_retries: int = _UPSTREAM_CONNECT_RETRIES,
        backoff: float = _UPSTREAM_RETRY_BACKOFF,
    ):
        self._proxy = proxy
        self._timeout = timeout
        self._connect_retries = connect_retries
        self._backoff = backoff

    async def stream(
        self,
        url: str,
        headers: dict,
        payload: dict,
        *,
        on_raw_chunk: Optional[Callable[[dict], None]] = None,
        body: Optional[bytes] = None,
    ) -> AsyncIterator[dict]:
        """建连 → SSE chunk 流。产出解析后的 JSON chunk。

        body 非 None 时用原始字节（如 zstd 压缩，Content-Encoding 由调用方在 headers 设），
        否则用 payload（json 序列化）。
        """
        client = get_client(self._proxy)
        resp = None
        for attempt in range(self._connect_retries + 1):
            try:
                if body is not None:
                    request = client.build_request("POST", url, headers=headers, content=body,
                                                   timeout=self._timeout)
                else:
                    request = client.build_request("POST", url, headers=headers, json=payload,
                                                   timeout=self._timeout)
                resp = await client.send(request, stream=True)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError,
                    httpx.RemoteProtocolError) as e:
                if attempt >= self._connect_retries:
                    raise
                logger.warning("SSE 上游连接失败，第 %s/%s 次重试: %s", attempt + 1,
                               self._connect_retries, e)
                await asyncio.sleep(self._backoff * (2 ** attempt))
        if resp is None:
            raise UpstreamHTTPError(0, "no response after connect retries")

        try:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")
                raise UpstreamHTTPError(resp.status_code, body)

            chunks = aiter_sse_json(resp, on_chunk=on_raw_chunk)
            try:
                while True:
                    yield await anext(chunks)
            except StopAsyncIteration:
                return
        finally:
            await resp.aclose()
