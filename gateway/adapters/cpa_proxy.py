"""CLIProxyAPI 数据面透明代理。

``/codex`` 是 CPA 的 OpenAI-compatible 数据面入口。代理只替换发往 CPA
的内部 Authorization，并在转发字节的同时做尽力而为的指标探测；不得改写
请求/响应协议，也不得因为观测失败影响下游。
"""

from __future__ import annotations

import re
import json
import time
from pathlib import Path

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from ..http_client import get_client
from ..logging.usage import gen_request_id, write_async
from ..observability import RequestContext, record_metric


CPA_BASE_URL = "http://127.0.0.1:8317"
CPA_CONFIG = Path("/opt/compose/cliproxyapi/config.yaml")
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
    "authorization",
}


def _cpa_api_key() -> str:
    """从 root-only CPA 配置读取内部 Key，不把凭据写进网关仓库。"""
    text = CPA_CONFIG.read_text(encoding="utf-8")
    match = re.search(r"(?m)^  - \"([^\"]+)\"\s*$", text)
    if not match:
        raise RuntimeError("CPA API Key 未配置")
    return match.group(1)


def _upstream_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP
    }
    headers["Authorization"] = f"Bearer {_cpa_api_key()}"
    return headers


def _downstream_headers(response: httpx.Response) -> dict[str, str]:
    return {
        key: value for key, value in response.headers.items()
        if key.lower() not in _HOP_BY_HOP
    }


def _cpa_upstream_path(suffix: str) -> str | None:
    """将客户端相对路径映射到 CPA 的 OpenAI-compatible ``/v1`` 数据面。

    CPA 的管理面不属于 Codex 数据面，故不从此入口暴露；``/codex/v1/...``
    也被接受，方便兼容把 ``/codex`` 或 ``/codex/v1`` 当 Base URL 的客户端。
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
                    usage: dict, status: str = "ok") -> None:
    elapsed = round(max(0.0, time.monotonic() - start), 3)
    output_tokens = usage.get("completion_tokens", 0) or 0
    generation_time = elapsed - (ttft or 0.0)
    tps = round(output_tokens / generation_time, 3) if generation_time >= 0.1 and output_tokens else None
    ctx = RequestContext(request_id=request_id, model=model, leaf_model=model, channel="cpa",
                         protocol="cpa-proxy", ttft=ttft, elapsed=elapsed, usage=usage,
                         status=status)
    record_metric(ctx)
    write_async(model_name=model, prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=output_tokens, ttft=ttft, elapsed_time=elapsed, tps=tps,
                request_id=request_id, cache_read_tokens=usage.get("cache_read_tokens", 0),
                log_type="cpa", leaf_model=model, status=status)


async def cpa_proxy(request: Request):
    """尽可能原样转发 ``/codex/{path}`` 到 CPA 数据面。"""
    suffix = request.path_params.get("path", "")
    upstream_path = _cpa_upstream_path(suffix)
    if upstream_path is None:
        return JSONResponse({"error": {"message": "CPA 管理面未通过 Codex 数据面暴露", "type": "invalid_request_error"}}, status_code=404)

    client = get_client(None, http2=False)
    request_id = gen_request_id()
    started = time.monotonic()
    body = await request.body()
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
        return JSONResponse({"error": {"message": f"CPA upstream unavailable: {exc}", "type": "upstream_error"}}, status_code=502)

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

    return StreamingResponse(stream_body(), status_code=response.status_code, headers=headers,
                             media_type=response.headers.get("content-type"))
