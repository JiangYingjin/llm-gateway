"""向量服务端点：/v1/embeddings 与 /v1/rerank（转发 OpenRouter）。

autorag 等下游可把 embedding / rerank 服务指向本网关（如 OPENAI_API_EMBEDDING_BASE
与 OPENAI_API_RERANKER_BASE 指向网关 /v1），统一鉴权、代理与用量日志，不再各自直连外部服务。

- POST /v1/embeddings -> OpenRouter /embeddings（默认 openai/text-embedding-3-small）
- POST /v1/rerank     -> OpenRouter /rerank（默认 qwen/qwen3-reranker-8b）

鉴权与 chat_completions 一致：Bearer sk-<USERNAME> 或 Bearer <JYJ_API_KEY>。
通道复用 CHANNELS["openrouter"]（含归属头），代理默认走 Clash（OpenRouter 需代理）。
"""

import json
import logging
import time

import httpx
from starlette.responses import JSONResponse, Response

from .http_client import get_client
from .logging.usage import gen_request_id, write_async as write_usage_log
from .providers.channel import CHANNELS
from .secrets import JYJ_API_KEY, USERNAME
from .settings import CLASH_PROXY_URL, VECTOR_EMBEDDING_MODEL, VECTOR_RERANK_MODEL

logger = logging.getLogger(__name__)

_VECTOR_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=10.0)


def _authorized(request) -> bool:
    auth = request.headers.get("Authorization") or ""
    return auth in (f"Bearer sk-{USERNAME}", f"Bearer {JYJ_API_KEY}")


async def _forward(request, endpoint: str, default_model: str, log_type: str) -> Response:
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    if not _authorized(request):
        return Response("无效的授权密钥", status_code=401, media_type="text/plain; charset=utf-8")
    try:
        data = json.loads(await request.body())
    except Exception:
        return JSONResponse({"error": {"message": "invalid JSON body", "code": 400}}, status_code=400)
    model = (data.get("model") or "").strip() or default_model
    payload = dict(data)
    payload["model"] = model

    ch = CHANNELS["openrouter"]
    base_url = ch.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {ch.api_key}", "Content-Type": "application/json"}
    if ch.headers:
        headers.update(ch.headers)
    proxy = CLASH_PROXY_URL if ch.proxy is None else (ch.proxy or None)
    client = get_client(proxy)

    start = time.time()
    rid = gen_request_id()
    try:
        resp = await client.post(f"{base_url}/{endpoint}", headers=headers, json=payload,
                                 timeout=_VECTOR_TIMEOUT)
    except httpx.HTTPError as e:
        logger.error("%s 上游连接失败: %s", log_type, e)
        return JSONResponse({"error": {"message": f"upstream error: {e}", "code": 502}},
                            status_code=502, headers={"X-Request-Id": rid})
    elapsed = round(time.time() - start, 3)
    body = resp.content
    try:
        usage = json.loads(body).get("usage") or {}
        # 成本拆分：OpenRouter 返回 cost_details 时按 prompt/completion 拆；
        # 无 cost_details（如 rerank）时整单归 prompt（向量无 completion 概念）
        cd = usage.get("cost_details") or {}
        cost_prompt = cd.get("upstream_inference_prompt_cost")
        cost_completion = cd.get("upstream_inference_completions_cost")
        if cost_prompt is None and cost_completion is None and usage.get("cost") is not None:
            cost_prompt, cost_completion = usage.get("cost"), 0
        write_usage_log(model_name=model,
                        prompt_tokens=usage.get("total_tokens") or usage.get("prompt_tokens") or 0,
                        completion_tokens=0, ttft=None, elapsed_time=elapsed,
                        cost_usd=usage.get("cost"), cost_prompt_usd=cost_prompt,
                        cost_completion_usd=cost_completion,
                        request_id=rid, cache_read_tokens=0, log_type=log_type, leaf_model=model,
                        status="ok" if resp.status_code == 200 else "error")
    except Exception as e:
        logger.warning("usage_log.write failed: %s", e)
    if resp.status_code != 200:
        logger.error("%s 上游错误 %s: %s", log_type, resp.status_code, body[:500])
    r = Response(content=body, status_code=resp.status_code, media_type="application/json")
    r.headers["X-Request-Id"] = rid
    return r


async def embeddings(request) -> Response:
    return await _forward(request, "embeddings", VECTOR_EMBEDDING_MODEL, "embedding")


async def rerank(request) -> Response:
    return await _forward(request, "rerank", VECTOR_RERANK_MODEL, "rerank")
