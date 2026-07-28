import json
from starlette.responses import Response, JSONResponse

from .config import MODEL_ALIASES, MODEL_CONFIGS
from .router import ChatCompletions

CHAT_MODELS = [
    "flash", "flash:or", "think", "think:or", "dsv4-flash", "dsv4-pro",
    "lite-preview", "lite-preview:or", "lite", "lite:or", "pro", "pro:or",
]


def _model_entry(model_id: str) -> dict:
    return {"id": model_id, "object": "model", "created": 1740000000, "owned_by": "jyj.cx"}


async def list_models(request):
    seen = set()
    models = []
    for slug in CHAT_MODELS:
        for mid in (f"jyj.cx/{slug}", slug):
            if mid not in seen:
                models.append(_model_entry(mid))
                seen.add(mid)
    for alias in MODEL_ALIASES:
        for mid in (f"jyj.cx/{alias}", alias):
            if mid not in seen:
                models.append(_model_entry(mid))
                seen.add(mid)
    for key in MODEL_CONFIGS:
        for mid in (f"jyj.cx/{key}", key):
            if mid not in seen:
                models.append(_model_entry(mid))
                seen.add(mid)
    return JSONResponse({"object": "list", "data": models})


async def chat_completions(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    try:
        chat_instance = ChatCompletions.from_body(data, request.headers.get("Authorization", ""))
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise
    result = chat_instance.process()
    return result


from .token_counter import count_tokens
