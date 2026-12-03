"""Token 计数：DeepSeek 官方 count_tokens 优先，本地估算兜底。

DeepSeek 官方只在 Anthropic 兼容面提供 ``/anthropic/v1/messages/count_tokens``
（2026-12-04 实测可用），因此 OpenAI 面的 ``/v1/count_tokens`` 先把
messages/tools 转成 Anthropic 格式再交给上游。非 DeepSeek 模型或上游不可用
时回退 ``gateway/token_estimation.py`` 的本地估算，保证端点始终可用。
"""

import json

from starlette.responses import JSONResponse

from .deepseek_count import count_anthropic_tokens
from .token_estimation import estimate_messages_tokens


def _text_of(content) -> str:
    """提取消息内容里的文本（OpenAI content 可为 str 或多模态 parts）。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
                parts.append(part.get("text") or "")
        return "\n".join(p for p in parts if p)
    return ""


def _image_block(part: dict) -> dict | None:
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        media_type = header[5:].split(";", 1)[0] or "image/png"
        return {"type": "image", "source": {
            "type": "base64", "media_type": media_type, "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _content_blocks(content) -> list:
    """OpenAI content → Anthropic content blocks。"""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return [{"type": "text", "text": json.dumps(content, ensure_ascii=False)}]
    blocks = []
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            blocks.append({"type": "text", "text": str(part)})
            continue
        kind = part.get("type")
        if kind in {"text", "input_text"}:
            blocks.append({"type": "text", "text": part.get("text") or ""})
        elif kind in {"image_url", "input_image"}:
            block = _image_block(part)
            blocks.append(block or {
                "type": "text", "text": json.dumps(part, ensure_ascii=False)})
        elif kind == "image" and "source" in part:
            blocks.append(part)
        else:
            blocks.append({"type": "text", "text": json.dumps(part, ensure_ascii=False)})
    return blocks


def _tool_to_anthropic(tool: dict) -> dict:
    if "function" not in tool:
        return tool  # 已是 Anthropic 风格（name + input_schema）
    fn = tool.get("function") or {}
    out = {
        "name": fn.get("name", ""),
        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
    }
    if fn.get("description"):
        out["description"] = fn["description"]
    return out


def _openai_to_anthropic(data: dict) -> dict:
    """把 OpenAI 风格 messages/tools 转成 Anthropic count_tokens 输入。

    JChat 只发 user + 多模态 content；这里同时覆盖 system、tool_calls 与
    tool 消息，无法一一映射的块退化为文本，保证仍可交给上游计数。
    """
    system_parts = []
    messages = []
    for msg in data.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content")
        if role in {"system", "developer"}:
            text = _text_of(content)
            if text:
                system_parts.append(text)
            continue
        if role == "tool":
            messages.append({"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": _text_of(content),
            }]})
            continue
        blocks = _content_blocks(content)
        if role == "assistant":
            for call in msg.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                blocks.append({
                    "type": "tool_use",
                    "id": call.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": arguments,
                })
        if blocks:
            messages.append({
                "role": "assistant" if role == "assistant" else "user",
                "content": blocks,
            })

    payload = {"model": data.get("model") or "ds/flash", "messages": messages}
    if system_parts:
        payload["system"] = "\n".join(system_parts)
    tools = [t for t in data.get("tools") or [] if isinstance(t, dict)]
    if tools:
        payload["tools"] = [_tool_to_anthropic(t) for t in tools]
    return payload


async def count_tokens(request):
    if request.method != "POST":
        return JSONResponse({"error": "Only POST requests are supported"}, status_code=405)
    try:
        data = json.loads(await request.body())
        messages = data.get("messages", [])
        model = data.get("model") or "ds/flash"
        total = await count_anthropic_tokens(_openai_to_anthropic(data))
        if total is None:
            total = estimate_messages_tokens(messages, model)
        return JSONResponse({"total_tokens": total, "model": model})
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)