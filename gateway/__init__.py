import json
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response, JSONResponse

from .settings import MODEL_ALIASES, MODEL_CONFIGS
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
    # 同步阻塞的 LLM 调用（SDK/上游 HTTP，可能数秒至数十秒）移入线程池，
    # 避免阻塞 event loop：非流式整个生成、流式仅构造 StreamingResponse（body 由
    # Starlette 在 iterate_in_threadpool 中逐 chunk 迭代，同样走 default executor）。
    return await run_in_threadpool(cc.process)


from .token_counter import count_tokens
