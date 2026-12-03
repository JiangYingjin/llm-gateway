"""CLIProxyAPI 数据面透明代理。

``/cpa`` 是 CPA 的 OpenAI-compatible 数据面入口。代理只替换发往 CPA
的内部 Authorization，并在转发字节的同时做尽力而为的指标探测；不得改写
请求/响应协议，也不得因为观测失败影响下游。
"""

from __future__ import annotations

import json
import time
import asyncio

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.websockets import WebSocket, WebSocketDisconnect
import websockets

from ..http_client import get_client
from ..logging.usage import gen_request_id, write_async
from ..observability import RequestContext, RequestLifecycle, record_metric
from ..secrets import CPA_API_KEY


CPA_BASE_URL = "http://127.0.0.1:8034"
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
    "authorization",
}


def _cpa_ws_url(path: str, query: str = "") -> str:
    """把 CPA HTTP 数据面地址转换为 WebSocket 地址。"""
    suffix = f"?{query}" if query else ""
    return f"{CPA_BASE_URL.replace('http://', 'ws://').replace('https://', 'wss://')}{path}{suffix}"


def _ws_upstream_headers(websocket: WebSocket) -> dict[str, str]:
    """复制协议相关请求头，同时把客户端凭据替换为 CPA 内部 Key。"""
    headers = {
        key: value for key, value in websocket.headers.items()
        if key.lower() not in _HOP_BY_HOP
        and not key.lower().startswith("sec-websocket-")
    }
    headers["Authorization"] = f"Bearer {CPA_API_KEY}"
    return headers


def _ws_observe(payload: str, started: float, state: dict) -> None:
    """只读解析 WebSocket JSON 帧；解析失败绝不影响透传。"""
    try:
        event = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if not isinstance(event, dict):
        return
    event_type = str(event.get("type") or "")
    if event_type:
        state["events"][event_type] = state["events"].get(event_type, 0) + 1
    if state["ttft"] is None and event_type.startswith("response.") and event_type not in {
        "response.created", "response.in_progress", "response.queued",
    }:
        state["ttft"] = round(max(0.0, time.monotonic() - started), 3)
    if event_type == "response.completed":
        response = event.get("response") or {}
        state["usage"] = _usage_from_cpa(response)
        state["service_tier"] = response.get("service_tier")
        state["completed"] = True


def _normalize_cpa_fast_mode(body: bytes) -> bytes:
    """兼容 CPA 当前只接受 priority 的 Codex Fast mode 别名。"""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict) or payload.get("service_tier") != "fast":
        return body
    payload["service_tier"] = "priority"
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _upstream_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP
    }
    headers["Authorization"] = f"Bearer {CPA_API_KEY}"
    return headers


def _downstream_headers(response: httpx.Response) -> dict[str, str]:
    return {
        key: value for key, value in response.headers.items()
        if key.lower() not in _HOP_BY_HOP
    }


def _cpa_upstream_path(suffix: str) -> str | None:
    """将客户端相对路径映射到 CPA 的 OpenAI-compatible ``/v1`` 数据面。

    CPA 的管理面不属于 Codex 数据面，故不从此入口暴露；``/cpa/v1/...``
    也被接受，方便兼容把 ``/cpa`` 或 ``/cpa/v1`` 当 Base URL 的客户端。
    """
    clean = suffix.strip("/")
    if not clean or clean.startswith("management"):
        return None
    return f"/{clean}" if clean == "v1" or clean.startswith("v1/") else f"/v1/{clean}"


def _iter_sse_events(buffer: bytes) -> tuple[list[dict], bytes]:
    """从已收到的 SSE 字节中提取完整 JSON data 事件，保留未完成尾部。"""
    events: list[dict] = []
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        line = line.rstrip(b"\r")
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].lstrip()
        if not raw or raw == b"[DONE]":
            continue
        try:
            event = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(event, dict):
            events.append(event)
    return events, buffer


def _is_response_endpoint(path: str) -> bool:
    return path == "/v1/responses" or path.startswith("/v1/responses/")


def _usage_from_cpa(data: dict) -> dict:
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "input_tokens": input_tokens,
        "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
        "cache_read_tokens": int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0),
    }


def _record_request(model: str, request_id: str, start: float, ttft: float | None,
                    usage: dict, status: str = "ok", transport: str = "http") -> None:
    elapsed = round(max(0.0, time.monotonic() - start), 3)
    output_tokens = usage.get("completion_tokens", 0) or 0
    generation_time = elapsed - (ttft or 0.0)
    tps = round(output_tokens / generation_time, 3) if generation_time >= 0.1 and output_tokens else None
    lifecycle = RequestLifecycle(RequestContext(
        request_id=request_id,
        model=model,
        route_model=model,
        leaf_model=model,
        channel="cpa",
        protocol="cpa-proxy",
        requested_protocol="cpa-proxy",
        client_surface="cpa",
        transport=transport,
    ))
    lifecycle.begin_attempt(
        {"_leaf_model": model, "channel": "cpa", "provider": "cpa-proxy"},
        protocol="cpa-proxy", transport=transport,
    )
    ctx = lifecycle.finish(
        status=status,
        error="CPA upstream unavailable" if status != "ok" else "",
        termination="error" if status != "ok" else "completed",
        usage=usage,
        elapsed=elapsed,
        ttft=ttft,
    )
    record_metric(ctx)
    write_async(model_name=model, prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=output_tokens, ttft=ttft, elapsed_time=elapsed, tps=tps,
                request_id=request_id, cache_read_tokens=usage.get("cache_read_tokens", 0),
                log_type="cpa", leaf_model=model, status=status)


async def cpa_websocket(websocket: WebSocket):
    """双向透传 CPA Responses WebSocket，并对消息做旁路观测。"""
    suffix = websocket.path_params.get("path", "")
    upstream_path = _cpa_upstream_path(suffix)
    if upstream_path is None or not _is_response_endpoint(upstream_path):
        await websocket.close(code=1008, reason="unsupported CPA websocket path")
        return

    await websocket.accept()
    request_id = gen_request_id()
    started = time.monotonic()
    state = {"events": {}, "ttft": None, "usage": {}, "service_tier": None, "completed": False}
    model_name = ""
    upstream = None
    try:
        upstream = await websockets.connect(
            _cpa_ws_url(upstream_path, websocket.scope.get("query_string", b"").decode()),
            additional_headers=_ws_upstream_headers(websocket),
            open_timeout=30,
            ping_interval=20,
            ping_timeout=20,
        )

        async def downstream_to_upstream():
            nonlocal model_name
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    return
                text = message.get("text")
                if text is not None:
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict) and parsed.get("model"):
                            model_name = str(parsed["model"])
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                    try:
                        normalized = _normalize_cpa_fast_mode(text.encode("utf-8")).decode("utf-8")
                    except UnicodeDecodeError:
                        normalized = text
                    await upstream.send(normalized)
                elif message.get("bytes") is not None:
                    await upstream.send(message["bytes"])

        async def upstream_to_downstream():
            async for message in upstream:
                if isinstance(message, bytes):
                    await websocket.send_bytes(message)
                    try:
                        _ws_observe(message.decode("utf-8"), started, state)
                    except UnicodeDecodeError:
                        pass
                else:
                    _ws_observe(message, started, state)
                    await websocket.send_text(message)

        forward_tasks = {
            asyncio.create_task(downstream_to_upstream()),
            asyncio.create_task(upstream_to_downstream()),
        }
        done, pending = await asyncio.wait(forward_tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            if task.exception() and not isinstance(task.exception(), (WebSocketDisconnect, websockets.ConnectionClosed)):
                raise task.exception()
    except (WebSocketDisconnect, websockets.ConnectionClosed, OSError, httpx.HTTPError):
        pass
    except Exception:
        try:
            await websocket.close(code=1011, reason="CPA websocket relay error")
        except Exception:
            pass
    finally:
        if upstream is not None:
            await upstream.close()
        try:
            await websocket.close()
        except Exception:
            pass
        _record_request(
            model_name, request_id, started, state["ttft"], state["usage"],
            "ok" if state["completed"] else "error", transport="websocket",
        )


async def cpa_proxy(request: Request):
    """尽可能原样转发 ``/cpa/{path}`` 到 CPA 数据面。"""
    suffix = request.path_params.get("path", "")
    upstream_path = _cpa_upstream_path(suffix)
    request_id = gen_request_id()
    if upstream_path is None:
        return JSONResponse(
            {
                "error": {
                    "message": f"CPA 管理面未通过 Codex 数据面暴露 [request_id={request_id}]",
                    "type": "invalid_request_error",
                },
                "request_id": request_id,
            },
            status_code=404,
            headers={"X-Request-Id": request_id},
        )

    client = get_client(None, http2=False)
    started = time.monotonic()
    body = await request.body()
    body = _normalize_cpa_fast_mode(body)
    try:
        model_name = str((json.loads(body) if body else {}).get("model", ""))
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        model_name = ""
    upstream = client.build_request(
        request.method,
        f"{CPA_BASE_URL}{upstream_path}",
        params=request.query_params,
        headers=_upstream_headers(request),
        content=body,
    )

    try:
        response = await client.send(upstream, stream=True)
    except (httpx.HTTPError, OSError) as exc:
        _record_request(model_name, request_id, started, None, {}, "error")
        return JSONResponse(
            {
                "error": {
                    "message": f"CPA upstream unavailable: {exc} [request_id={request_id}]",
                    "type": "upstream_error",
                },
                "request_id": request_id,
            },
            status_code=502,
            headers={"X-Request-Id": request_id},
        )

    headers = _downstream_headers(response)
    async def stream_body():
        buffer = b""
        inspected = bytearray()
        ttft = None
        usage = {}
        completed = response.status_code < 400
        content_type = response.headers.get("content-type", "").lower()
        try:
            async for chunk in response.aiter_raw():
                # 观测只读取副本；下游永远收到上游的原始 chunk。
                if len(inspected) < 8 * 1024 * 1024:
                    inspected.extend(chunk[:8 * 1024 * 1024 - len(inspected)])
                if "text/event-stream" in content_type:
                    buffer += chunk
                    events, buffer = _iter_sse_events(buffer)
                    for event in events:
                        event_type = str(event.get("type", ""))
                        if ttft is None and event_type.startswith("response.") and event_type not in {
                            "response.created", "response.in_progress", "response.queued",
                        }:
                            ttft = round(max(0.0, time.monotonic() - started), 3)
                        if event_type == "response.completed":
                            completed = True
                            usage = _usage_from_cpa(event.get("response") or {})
                yield chunk
        finally:
            await response.aclose()
            if _is_response_endpoint(upstream_path) and not usage and "text/event-stream" not in content_type:
                try:
                    usage = _usage_from_cpa(json.loads(inspected))
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                    usage = {}
            if _is_response_endpoint(upstream_path):
                _record_request(model_name, request_id, started, ttft, usage,
                                "ok" if completed else "error")

    headers["X-Request-Id"] = request_id
    return StreamingResponse(stream_body(), status_code=response.status_code, headers=headers,
                             media_type=response.headers.get("content-type"))
