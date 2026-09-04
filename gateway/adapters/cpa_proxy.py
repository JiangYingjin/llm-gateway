"""CLIProxyAPI 透明代理入口。

客户端使用 ``/codex`` 作为 Base URL 时，网关保留请求/响应体和 SSE 事件，
仅负责注入 CPA 的内部 API Key，并把上游地址隐藏在本机。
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
    """转发 ``/codex/{path}`` 到 CPA 的对应 OpenAI-compatible 路径。"""
    suffix = request.path_params.get("path", "").lstrip("/")
    if suffix == "models":
        upstream_path = "/v1/models"
    elif suffix == "v1/models":
        upstream_path = "/v1/models"
    elif suffix == "responses":
        upstream_path = "/v1/responses"
    elif suffix == "v1/responses":
        upstream_path = "/v1/responses"
    else:
        return JSONResponse({"error": {"message": "CPA 仅开放 models 和 responses", "type": "invalid_request_error"}}, status_code=404)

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
        return JSONResponse({"error": {"message": f"CPA upstream unavailable: {exc}", "type": "upstream_error"}}, status_code=502)

    headers = _downstream_headers(response)
    if response.status_code >= 400:
        data = await response.aread()
        await response.aclose()
        _record_request(model_name, request_id, started, None, {}, "error")
        return Response(data, status_code=response.status_code, headers=headers, media_type=response.headers.get("content-type"))

    content_type = response.headers.get("content-type", "")
    if upstream_path == "/v1/models" or "text/event-stream" not in content_type:
        data = await response.aread()
        await response.aclose()
        if upstream_path == "/v1/responses":
            try:
                usage = _usage_from_cpa(json.loads(data))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                usage = {}
            _record_request(model_name, request_id, started, None, usage)
        return Response(data, status_code=response.status_code, headers=headers,
                        media_type=response.headers.get("content-type"))

    async def stream_body():
        buffer = b""
        ttft = None
        usage = {}
        try:
            async for chunk in response.aiter_raw():
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if not line.startswith(b"data: "):
                        continue
                    try:
                        event = json.loads(line[6:].strip())
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    event_type = event.get("type", "")
                    if event_type == "response.output_text.delta" and ttft is None:
                        ttft = round(max(0.0, time.monotonic() - started), 3)
                    if event_type == "response.completed":
                        usage = _usage_from_cpa(event.get("response") or {})
                yield chunk
        finally:
            await response.aclose()
            _record_request(model_name, request_id, started, ttft, usage)

    return StreamingResponse(stream_body(), status_code=response.status_code, headers=headers,
                             media_type=response.headers.get("content-type"))
