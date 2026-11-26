"""传输层（PROP-083 P3）：SSE/WS/HTTP 统一传输抽象。

Transport 只负责「字节/帧 → 内部事件流」前的网络传输：请求描述、建连、连接重试、
状态检查、SSE chunk 流、TTFT、关流；协议层只做 payload 构造与 chunk 解析（协议语义）。

- SSETransport：httpx 流式 + SSE chunk 产出（当前唯一实现，从 openai_chat/openai_responses 抽出）
- HTTPTransport：HTTP JSON/字节请求，返回状态、响应头和 body（原生 Responses 非流式）
- WebSocketTransport：PROP-082（连接池 + previous_response_id 增量续聊）的请求级会话封装，见 ``ws_transport.py``

设计：协议×传输可组合（openai-responses×SSE / openai-responses×WS / openai-chat×SSE ...）。
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Optional, TypeVar
from urllib.parse import urlsplit

import httpx

try:  # zstd 是可选优化：缺失时自动回退 gzip
    import zstandard as zstd
except Exception:  # noqa: BLE001
    zstd = None

from ..http_client import get_client
from ..request_limits import OPENROUTER_COMPRESSED_BODY_LIMIT, OPENROUTER_RAW_BODY_LIMIT
from .base import aiter_sse_json

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# ── 请求体压缩（200k token 请求的 TTFT 主要花在「上传」上）──────────────────
# 实测（2026-11-16，233k tokens）：请求体 0.8MB，直连 OpenRouter 上行只有 0.7MB/s，
# 光上传就 1.1-2.0s；gzip 后 0.018MB，首 delta 2.3-3.2s → 1.5-1.9s（直连）/
# 1.15s → 0.78s（经 SG 代理）。压缩本身 1-3ms，值得默认开启。
# 2026-11-17 起优先 zstd level 3：OpenRouter 实测接受 Content-Encoding: zstd，
# 744KB 请求体压缩从 gzip L6 的 21.5ms 降到 1.75ms（体积 112KB → 135KB，
# 上行差异在噪声内），大幅减少 event loop 阻塞；zstd 不可用时回退 gzip L1。
# 只对**已验证接受对应编码**的上游打开；其它通道保持原样，避免被当成坏 JSON 直接 400。
_REQUEST_COMPRESS_ENABLED = os.environ.get("LLM_REQUEST_GZIP", "1") not in (
    "0", "false", "False", "no",
)
_REQUEST_GZIP_HOSTS = tuple(
    h.strip().lower()
    for h in os.environ.get("LLM_REQUEST_GZIP_HOSTS", "openrouter.ai").split(",")
    if h.strip()
)
_REQUEST_GZIP_MIN_BYTES = int(os.environ.get("LLM_REQUEST_GZIP_MIN_BYTES", "1024"))
_REQUEST_ZSTD_ENABLED = os.environ.get("LLM_REQUEST_ZSTD", "1") not in (
    "0", "false", "False", "no",
)
_REQUEST_ZSTD_LEVEL = int(os.environ.get("LLM_REQUEST_ZSTD_LEVEL", "3"))

_UPSTREAM_CONNECT_RETRIES = 2
_UPSTREAM_RETRY_BACKOFF = 0.5
_FIRST_EVENT_RETRY_BACKOFF = 0.5
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)


@dataclass(frozen=True, slots=True)
class TransportRequest:
    """一次上游请求的统一描述。

    ``payload`` 保留协议层构造的结构化请求；``body`` 仅在需要 zstd 等原始编码时
    覆盖实际发送字节。HTTP、SSE 和 WebSocket 握手/发送共享同一元数据形态。
    """

    url: str
    headers: dict
    payload: dict
    body: Optional[bytes] = None


def _coerce_request(
    request_or_url: TransportRequest | str,
    headers: Optional[dict] = None,
    payload: Optional[dict] = None,
    *,
    body: Optional[bytes] = None,
) -> TransportRequest:
    """兼容旧的三参数传输调用，同时把内部路径收敛到 TransportRequest。"""
    if isinstance(request_or_url, TransportRequest):
        if headers is not None or payload is not None or body is not None:
            raise TypeError("TransportRequest 不应再传 headers/payload/body")
        return request_or_url
    if headers is None or payload is None:
        raise TypeError("旧式传输调用必须同时提供 url、headers、payload")
    return TransportRequest(request_or_url, headers, payload, body)


def _gzip_host_allowed(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in _REQUEST_GZIP_HOSTS)


# 压缩通道的解压后体积上限（OpenRouter 实测：>8388608 直接 413；identity 可到 ~30MiB）。
_COMPRESSED_BODY_LIMITS = {"openrouter.ai": OPENROUTER_COMPRESSED_BODY_LIMIT}
# identity 通道的可用上限；超过则本地 413，避免先传 30MB 再吃前端 HTML 413。
_RAW_BODY_LIMITS = {"openrouter.ai": OPENROUTER_RAW_BODY_LIMIT}


def _host_limit(url: str, limits: dict[str, int]) -> Optional[int]:
    host = (urlsplit(url).hostname or "").lower()
    for h, limit in limits.items():
        if host == h or host.endswith("." + h):
            return limit
    return None


def _compressed_body_limit(url: str) -> Optional[int]:
    return _host_limit(url, _COMPRESSED_BODY_LIMITS)


def _raw_body_limit(url: str) -> Optional[int]:
    return _host_limit(url, _RAW_BODY_LIMITS)


def _encode_json(payload: dict) -> bytes:
    # 与 httpx 的 json= 编码保持一致，便于同一请求在压缩前后字节等价
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def maybe_gzip_request(request: TransportRequest) -> TransportRequest:
    """对白名单上游的大请求体做压缩，返回新的 TransportRequest（否则原样返回）。

    优先 zstd（CPU 约为 gzip L6 的 1/12，体积接近），不可用时回退 gzip L1。
    只在请求体超过阈值、上游在允许名单、且尚未带 Content-Encoding 时生效；
    已有编码（如 Codex 的 zstd）不重复压缩。

    关键护栏：OpenRouter 的压缩请求在**解压后**超过 8 MiB 会直接 413；此时必须
    改走 identity（未压缩）通道（实测可到 ~30 MiB），而不是把能过的请求压死。
    """
    if not _REQUEST_COMPRESS_ENABLED or not _gzip_host_allowed(request.url):
        return request
    if any(k.lower() == "content-encoding" for k in request.headers):
        return request
    body = request.body if request.body is not None else _encode_json(request.payload)
    if len(body) < _REQUEST_GZIP_MIN_BYTES:
        return request
    raw_limit = _raw_body_limit(request.url)
    if raw_limit is not None and len(body) > raw_limit:
        msg = (
            f"请求体 {len(body) / 1048576:.1f}MB 超过网关允许的未压缩上限 "
            f"{raw_limit / 1048576:.0f}MB；请减少上下文或图片后重试"
        )
        logger.warning("%s: %s", urlsplit(request.url).hostname or "?", msg)
        raise UpstreamHTTPError(
            413, json.dumps({"error": {"message": msg, "code": 413}}, ensure_ascii=False)
        )
    limit = _compressed_body_limit(request.url)
    if limit is not None and len(body) > limit:
        logger.info(
            "请求体 %.2fMB 超过压缩通道上限 %.2fMB，改走未压缩通道: %s",
            len(body) / 1048576, limit / 1048576,
            urlsplit(request.url).hostname or "?",
        )
        return request
    if _REQUEST_ZSTD_ENABLED and zstd is not None:
        encoding, packed = "zstd", zstd.ZstdCompressor(level=_REQUEST_ZSTD_LEVEL).compress(body)
    else:
        encoding, packed = "gzip", gzip.compress(body, compresslevel=1)
    headers = dict(request.headers)
    headers["Content-Encoding"] = encoding
    log = logger.info if len(body) >= 262_144 else logger.debug
    log("请求体 %s 压缩: %s %.2fMB -> %.2fMB", encoding,
        urlsplit(request.url).hostname or "?", len(body) / 1048576, len(packed) / 1048576)
    return TransportRequest(request.url, headers, request.payload, packed)


class UpstreamHTTPError(Exception):
    """上游 HTTP 非 200。携带 status、原始 body 与 Retry-After（若有）。

    Retry-After 只在上游真的给出时才非 None；OpenRouter 代理的 provider 侧 429
    不带该头（实测），所以冷却不能依赖它，只能作为优先信号。
    """

    def __init__(self, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    """解析 Retry-After（秒数；HTTP-date 形式返回 None，交由既有退避兜底）。"""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


class FirstEventTimeoutError(TimeoutError):
    """传输已建立但首个上游事件在时限内未到达。"""


async def aiter_first_event_timeout(
    source: AsyncIterator[_T],
    timeout: float,
    *,
    error_message: str | None = None,
) -> AsyncIterator[_T]:
    """只对异步事件流的首个事件施加超时，后续事件不受该超时影响。

    ``source`` 可以是原始传输帧流，也可以是协议已解析的内部事件流。后者用于
    Responses WebSocket：首个原始帧可能只是 ``response.created``，不能误判为首个
    可见事件；超时边界因此由传输层统一执行，但语义仍由调用方选择。
    """
    iterator = source.__aiter__()
    try:
        first = await asyncio.wait_for(anext(iterator), timeout=timeout)
    except StopAsyncIteration:
        return
    except asyncio.TimeoutError as exc:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()
        raise FirstEventTimeoutError(
            error_message or f"上游 {timeout:g}s 内未收到首个传输事件"
        ) from exc

    yield first
    async for item in iterator:
        yield item


class HTTPTransport:
    """一次 HTTP 请求传输；协议层负责构造 payload 和解释响应语义。"""

    def __init__(self, *, proxy: Optional[str] = None,
                 timeout: httpx.Timeout = _UPSTREAM_TIMEOUT):
        self._proxy = proxy
        self._timeout = timeout

    async def request(
        self,
        request_or_url: TransportRequest | str,
        headers: Optional[dict] = None,
        payload: Optional[dict] = None,
        *,
        body: Optional[bytes] = None,
    ) -> tuple[int, dict, bytes]:
        request_data = maybe_gzip_request(
            _coerce_request(request_or_url, headers, payload, body=body)
        )
        client = get_client(self._proxy)
        if request_data.body is not None:
            request = client.build_request(
                "POST", request_data.url, headers=request_data.headers,
                content=request_data.body, timeout=self._timeout,
            )
        else:
            request = client.build_request(
                "POST", request_data.url, headers=request_data.headers,
                json=request_data.payload, timeout=self._timeout,
            )
        response = await client.send(request, stream=True)
        try:
            return response.status_code, dict(response.headers), await response.aread()
        finally:
            await response.aclose()


class SSETransport:
    """SSE 传输：建连（连接重试）→ 状态检查 → SSE chunk 流 → 关流。

    provider 调用 stream(url, headers, payload) 获得 JSON chunk 流；
    非 200 抛 UpstreamHTTPError；连接/流错误由调用方按 httpx 连接错误 / StreamInterrupted 处理。
    ``stream_with_first_event_retry`` 额外提供传输级首事件超时重试，确保重连只发生在
    客户端尚未看到任何上游事件之前。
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
        request_or_url: TransportRequest | str,
        headers: Optional[dict] = None,
        payload: Optional[dict] = None,
        *,
        on_raw_chunk: Optional[Callable[[dict], None]] = None,
        body: Optional[bytes] = None,
    ) -> AsyncIterator[dict]:
        """建连 → SSE chunk 流。产出解析后的 JSON chunk。

        body 非 None 时用原始字节（如 zstd 压缩，Content-Encoding 由调用方在 headers 设），
        否则用 payload（json 序列化）。
        """
        request_data = maybe_gzip_request(
            _coerce_request(request_or_url, headers, payload, body=body)
        )
        client = get_client(self._proxy)
        resp = None
        for attempt in range(self._connect_retries + 1):
            try:
                if request_data.body is not None:
                    request = client.build_request(
                        "POST", request_data.url, headers=request_data.headers,
                        content=request_data.body,
                        timeout=self._timeout,
                    )
                else:
                    request = client.build_request(
                        "POST", request_data.url, headers=request_data.headers,
                        json=request_data.payload,
                        timeout=self._timeout,
                    )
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
                raise UpstreamHTTPError(resp.status_code, body,
                                        parse_retry_after(resp.headers.get("Retry-After")))

            chunks = aiter_sse_json(resp, on_chunk=on_raw_chunk)
            try:
                while True:
                    yield await anext(chunks)
            except StopAsyncIteration:
                return
        finally:
            await resp.aclose()

    async def stream_with_first_event_retry(
        self,
        request_or_url: TransportRequest | str,
        headers: Optional[dict] = None,
        payload: Optional[dict] = None,
        *,
        first_event_timeout: float,
        first_event_retries: int = 0,
        on_raw_chunk: Optional[Callable[[dict], None]] = None,
        body: Optional[bytes] = None,
    ) -> AsyncIterator[dict]:
        """在传输层处理首事件超时重试。

        只有首个 JSON chunk 到达前才会重新建连；一旦产出任何 chunk，后续流中断
        由协议/执行器决定是否允许 failover，传输层不会重放已暴露的请求。
        """
        request_data = _coerce_request(request_or_url, headers, payload, body=body)
        timeout_retries = max(0, int(first_event_retries))
        attempt = 0
        while True:
            chunks = self.stream(request_data, on_raw_chunk=on_raw_chunk)
            got_first = False
            try:
                while True:
                    try:
                        item = (
                            await asyncio.wait_for(anext(chunks), timeout=first_event_timeout)
                            if not got_first else await anext(chunks)
                        )
                    except StopAsyncIteration:
                        return
                    got_first = True
                    yield item
            except asyncio.TimeoutError as exc:
                await chunks.aclose()
                if attempt >= timeout_retries:
                    raise FirstEventTimeoutError(
                        f"上游 {first_event_timeout:g}s 内未收到首个传输事件"
                    ) from exc
                attempt += 1
                logger.warning(
                    "SSE 首事件超时，传输层重新建连（%s/%s）",
                    attempt, timeout_retries,
                )
                # 避免上游尚在处理大请求时立即重复提交；重试次数很少，
                # 这里只保留一个短暂退避，不改变正常流式请求的后续延迟。
                await asyncio.sleep(_FIRST_EVENT_RETRY_BACKOFF * (2 ** (attempt - 1)))
