import json
import os
import re
import time

from starlette.responses import Response, JSONResponse

from .settings import (MODEL_ALIASES, MODEL_CONFIGS, CODEX_MODEL_SLUGS,
                       input_modalities_of, output_modalities_of, reasoning_of)
from .catalogs import JCHAT_CATALOG, get_catalog
from .chat import ChatCompletions, FailoverError

# 请求级 4xx：不重试、不冷却，直接把状态码透传给客户端。
_CLIENT_ERROR_STATUSES = frozenset({400, 404, 409, 413, 422, 429})
_STATUS_RE = re.compile(r"\((\d{3})\)")


def _client_status_from_error(message: str) -> int | None:
    for match in _STATUS_RE.finditer(message or ""):
        status = int(match.group(1))
        if status in _CLIENT_ERROR_STATUSES:
            return status
    return None


def _model_entry(mid: str) -> dict:
    """模型条目元信息。

    模态字段对齐 OpenAI 模型 catalog / OpenRouter 的 architecture 约定：
    - ``input_modalities``：模型可接受的输入模态（含 "image" 即可收图）
    - ``output_modalities``：模型可产生的输出模态
    - ``architecture.modality``：OpenRouter 风格的简写串（如 ``text+image->text``）
    - ``reasoning``：推理/思考能力（``{"enabled": bool, "variants": [...], "defaultVariant": ...}``）；
      客户端（ZCode 等）据此决定是否展示思考过程。缺该字段时客户端会静默不显示，
      即便上游 runtime 实际返回了 reasoning——这是 2026-11-10 排查 dsv4f 不显示思考过程的根因。
    路由模型按候选并集给出「可接受」的模态；实际落点由候选过滤保证只选支持的叶子。
    """
    in_mods = input_modalities_of(mid)
    out_mods = output_modalities_of(mid)
    return {
        "id": mid,
        "object": "model",
        "created": 1740000000,
        "input_modalities": in_mods,
        "output_modalities": out_mods,
        "architecture": {
            "input_modalities": in_mods,
            "output_modalities": out_mods,
            "modality": f"{'+'.join(in_mods)}->{'+'.join(out_mods)}",
        },
        "reasoning": reasoning_of(mid),
    }


def _runtime_info() -> dict:
    return {
        "instance": os.environ.get("GATEWAY_INSTANCE", ""),
        "version": os.environ.get("GATEWAY_VERSION", ""),
    }


async def healthz(request):
    """存活探针（不鉴权）：蓝绿部署/OpenResty 用。"""
    return JSONResponse(
        {
            "ok": True,
            "ts": time.time(),
            **_runtime_info(),
        }
    )


async def readyz(request):
    """就绪探针（不鉴权）：启动期配置校验已通过即可；上游可达性属于运行时健康。"""
    return JSONResponse(
        {
            "ok": True,
            "ready": True,
            **_runtime_info(),
        }
    )


async def list_models(request):
    seen = set()
    models = []
    for mid in [*JCHAT_CATALOG["models"], *MODEL_ALIASES, *MODEL_CONFIGS]:
        if mid in seen:
            continue
        # PROP-090：内部端点（如 or-pi/dsf）可按名调用，但不对外列出。
        if (MODEL_CONFIGS.get(mid) or {}).get("internal"):
            continue
        models.append(_model_entry(mid)); seen.add(mid)
    return JSONResponse({"object": "list", "data": models})


async def client_catalog(request):
    """返回部署侧客户端目录；与 OpenAI 兼容的全量 /v1/models 分开。"""
    catalog = get_catalog(request.path_params["catalog_id"])
    if catalog is None:
        return JSONResponse({"error": "unknown_catalog"}, status_code=404)
    return JSONResponse(catalog)


async def codex_models(request):
    """网关原生 /codex 面的模型列表（白名单，即 Codex 可切换的模型集合）。

    Codex 客户端会请求 ``{base_url}/models``（实证：GET /v1/models?client_version=...），
    故 base_url 指向 ``/codex`` 时，本响应即其 /model 可选集合。
    """
    seen = set()
    models = []
    for mid in CODEX_MODEL_SLUGS:
        if mid in seen or (mid not in MODEL_CONFIGS and mid not in MODEL_ALIASES):
            continue
        models.append(_model_entry(mid)); seen.add(mid)
    return JSONResponse({"object": "list", "data": models})


async def chat_completions(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    try:
        cc = ChatCompletions.from_body(
            data, request.headers.get("Authorization", ""), body_bytes=len(body)
        )
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise
    # 原生异步路径：provider 层全部为 async 生成器（httpx.AsyncClient / genai aio），
    # event loop 直接承载高并发，无需线程池桥接。残留的少量同步 IO（mem0 检索、
    # 路由期 Redis 读、非流式最终日志落库）在 process 内部用 asyncio.to_thread 小范围隔离。
    try:
        return await cc.process()
    except FailoverError as exc:
        status = _client_status_from_error(str(exc)) or 502
        request_id = getattr(exc, "request_id", "") or ""
        message = str(exc)
        if request_id:
            message = f"{message} [request_id={request_id}]"
        body = {"error": {"message": message, "code": status}}
        headers = {}
        if request_id:
            body["request_id"] = request_id
            headers["X-Request-Id"] = request_id
        return JSONResponse(body, status_code=status, headers=headers)


from .token_counter import count_tokens
