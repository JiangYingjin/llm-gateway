import json
from starlette.responses import Response, JSONResponse

from .settings import MODEL_ALIASES, MODEL_CONFIGS, CODEX_MODEL_SLUGS
from .chat import ChatCompletions

CHAT_MODELS = [
    "flash", "flash:or", "think", "think:or", "dsv4-flash", "dsv4-pro",
    "lite-preview", "lite-preview:or", "lite", "lite:or",
]


def _model_entry(mid: str) -> dict:
    return {"id": mid, "object": "model", "created": 1740000000}


async def list_models(request):
    seen = set()
    models = []
    for mid in [*CHAT_MODELS, *MODEL_ALIASES, *MODEL_CONFIGS]:
        if mid not in seen:
            models.append(_model_entry(mid)); seen.add(mid)
    return JSONResponse({"object": "list", "data": models})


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
        cc = ChatCompletions.from_body(data, request.headers.get("Authorization", ""))
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise
    # 原生异步路径：provider 层全部为 async 生成器（httpx.AsyncClient / genai aio），
    # event loop 直接承载高并发，无需线程池桥接。残留的少量同步 IO（mem0 检索、
    # 路由期 Redis 读、非流式最终日志落库）在 process 内部用 asyncio.to_thread 小范围隔离。
    return await cc.process()


from .token_counter import count_tokens
