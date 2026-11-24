"""Token 计数：本地估算，不依赖上游模型可用性。

原实现调用 Gemini ``count_tokens``；2026-11 起该官方接口对当前出口返回
``400 FAILED_PRECONDITION``（User location is not supported），Django 侧同名
实现同样只得到 500。按模型族选择 tokenizer 的本地估算见
``gateway/token_estimation.py``。
"""

import json

from starlette.responses import JSONResponse

from .token_estimation import estimate_messages_tokens


async def count_tokens(request):
    if request.method != "POST":
        return JSONResponse({"error": "Only POST requests are supported"}, status_code=405)
    try:
        data = json.loads(await request.body())
        messages = data.get("messages", [])
        model = data.get("model") or "ds/flash"
        total = estimate_messages_tokens(messages, model)
        return JSONResponse({"total_tokens": total, "model": model})
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
