"""Token 计数：本地 tiktoken 估算，不依赖上游模型可用性。

原实现调用 Gemini ``count_tokens``；2026-11 起该官方接口对当前出口返回
``400 FAILED_PRECONDITION``（User location is not supported），Django 侧同名
实现同样只得到 500。JChat 仅用此接口做上下文预算展示，精度要求不高，改为
本地估算：文本用 tiktoken ``o200k_base``，图片按固定值折算。
"""

import json

import tiktoken
from starlette.responses import JSONResponse

_ENCODING = tiktoken.get_encoding("o200k_base")
_MESSAGE_OVERHEAD = 3
_IMAGE_TOKENS = 258


def _text_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _content_tokens(content) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return _text_tokens(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, str):
                total += _text_tokens(part)
            elif isinstance(part, dict):
                part_type = part.get("type")
                if part_type in {"text", "input_text"}:
                    total += _text_tokens(part.get("text") or "")
                elif part_type in {"image_url", "input_image", "image"}:
                    total += _IMAGE_TOKENS
                else:
                    total += _text_tokens(json.dumps(part, ensure_ascii=False))
            else:
                total += _text_tokens(str(part))
        return total
    return _text_tokens(json.dumps(content, ensure_ascii=False))


def _message_tokens(message) -> int:
    if not isinstance(message, dict):
        return _text_tokens(str(message))
    total = _MESSAGE_OVERHEAD + _content_tokens(message.get("content"))
    for key, value in message.items():
        if key == "content":
            continue
        total += _text_tokens(f"{key}{json.dumps(value, ensure_ascii=False)}")
    return total


async def count_tokens(request):
    if request.method != "POST":
        return JSONResponse({"error": "Only POST requests are supported"}, status_code=405)
    try:
        data = json.loads(await request.body())
        messages = data.get("messages", [])
        model = data.get("model", "gemini-2.5-flash")
        total = sum(_message_tokens(message) for message in messages)
        return JSONResponse({"total_tokens": total, "model": model})
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
