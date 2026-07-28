"""Chat Completions 请求/响应异步写入 MongoDB，用于可观测与排查。

仅在 config.CHAT_COMPLETIONS_LOG_MONGO=True 时写入。
库/集合：default.chat_completion_logs（与 MySQL 的 default 库约定一致，杂项表/集合统一放 default 便于管理）。
集合在首次 insert_one 时由 MongoDB 自动创建。建议预先运行脚本建集合与 created_at 索引（不设 TTL，日志长期保留便于检索）：
  python3 scripts/ensure_chat_completion_logs_mongo.py

存储瘦身：prompt_tokens >= 10000 时自动裁剪 request body：
- tools 数组 → tools_count: int
- 第一轮：messages 从后往前保留到倒数第一个 role=user（含），之前舍弃
- 第二轮：再精简到 [倒数第一个 user, 倒数第一个 assistant 至末尾]，中间 message 舍弃
- discarded_messages_count：累计所有被舍弃的 message 总数
- _discarded_middle_messages: True 表示第二轮已执行

文档格式（推荐）：
- 成功：status="ok"，含 request/response（content、usage、tool_calls_count、tool_calls 数组）、elapsed、ttft、provider、preset；若请求体带 user_id 或 mem0_user_id 则写 top-level user_id 便于按用户区分会话。
- 失败：status="error"，含 request、error_message、elapsed（若有）、provider/preset（若有）；response 可为空。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# 与 MySQL 一致：杂项集合统一放 default 库，便于备份与管理
_MONGO_DB = "default"
_MONGO_COLLECTION = "chat_completion_logs"


def _safe_serialize(obj: Any) -> Any:
    """转为可 JSON 序列化、适合 MongoDB 的结构；若序列化失败则返回占位。"""
    try:
        json.dumps(obj, ensure_ascii=False)
        return obj
    except (TypeError, ValueError):
        return {"_serialize_error": str(type(obj))}


_PROMPT_TOKENS_TRIM_THRESHOLD = 10000


def _estimate_prompt_tokens(request_body: dict) -> int:
    """用 tiktoken 估算请求体的 prompt token 数，作为 fallback 阈值判断。"""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        return 0
    total = 0
    messages = request_body.get("messages", [])
    for msg in messages:
        content = msg.get("content")
        if content and isinstance(content, str):
            total += len(enc.encode(content, disallowed_special=()))
        tc = msg.get("tool_calls")
        if tc and isinstance(tc, list):
            for call in tc:
                fn = call.get("function", {})
                args = fn.get("arguments", "")
                if isinstance(args, str):
                    total += len(enc.encode(args, disallowed_special=()))
    tools = request_body.get("tools")
    if tools:
        total += len(enc.encode(json.dumps(tools), disallowed_special=()))
    return total


_BASE64_IMAGE_REPLACEMENT = "[base64 image omitted]"


def _strip_base64_images_from_messages(request_body: dict) -> dict:
    """遍历 messages 的 content（string 或 list），将 base64 image_url 替换为简短文本。"""
    cleaned = dict(request_body)
    messages = cleaned.get("messages", [])
    if not messages:
        return cleaned
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            had_b64 = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    if url.startswith("data:") and url.count(",") == 1:
                        part["type"] = "text"
                        part["text"] = _BASE64_IMAGE_REPLACEMENT
                        part.pop("image_url", None)
                        had_b64 = True
            if had_b64:
                msg["_had_base64_images"] = True
        elif isinstance(content, str):
            # 极少数情况 content 是纯 text 含 data:image，不做额外处理
            pass
    return cleaned


def _trim_request_body(request_body: dict, response_usage: dict | None) -> dict:
    """大请求瘦身：prompt_tokens >= 10000 时裁剪 request body 以节省存储。

    规则：
    - tools 数组 → 替换为 tools_count: int
    - messages 从后往前保留到倒数第一个 role=user（含），之前的舍弃
    - 再只保留 [倒数第一个 user, 倒数第一个 assistant 至末尾]，中间大量 tool 轮次丢弃
    - 其余顶层字段（model, stream, max_tokens, temperature 等）完整保留
    """
    prompt_tokens = 0
    if response_usage:
        prompt_tokens = response_usage.get("prompt_tokens", 0) or 0
    if not prompt_tokens:
        prompt_tokens = _estimate_prompt_tokens(request_body)
    if prompt_tokens < _PROMPT_TOKENS_TRIM_THRESHOLD:
        return request_body

    trimmed = dict(request_body)
    discarded_cnt = 0
    messages = request_body.get("messages", [])
    if messages:
        keep_start = 0
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                keep_start = i
                break
        discarded_cnt += keep_start
        trimmed["messages"] = messages[keep_start:]
        # 第二轮：只保留倒数第一个 user（[0]）和倒数第一个 assistant 至末尾
        msgs = trimmed["messages"]
        if len(msgs) > 1:
            last_asst = -1
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "assistant":
                    last_asst = i
                    break
            if last_asst > 0:
                discarded_cnt += last_asst - 1
                trimmed["messages"] = [msgs[0]] + msgs[last_asst:]
                trimmed["_discarded_middle_messages"] = True
        if discarded_cnt > 0:
            trimmed["discarded_messages_count"] = discarded_cnt
    tools = request_body.get("tools")
    if tools is not None:
        trimmed["tools_count"] = len(tools)
        trimmed.pop("tools", None)
    # 第三步：对剩余 messages 中的 base64 image_url 替换为简短文本
    trimmed = _strip_base64_images_from_messages(trimmed)
    return trimmed


def write_async(
    request_id: str,
    model: str,
    request_body: Dict[str, Any],
    response_content: str,
    response_usage: Dict | None,
    response_tool_calls: List | None,
    elapsed: float,
    ttft: float | None,
    status: str = "ok",
    *,
    provider: str | None = None,
    preset: str | None = None,
    error_message: str | None = None,
    user_id: str | None = None,
    response_images: List | None = None,
    generation_id: str | None = None,
    response_reasoning: str | None = None,
) -> None:
    """在后台线程写入一条 chat completion 日志到 MongoDB，不阻塞主请求。

    成功：status='ok'，含完整 request/response。
    失败：status='error'，含 request、error_message；response 可为空。
    """
    from ..config import CHAT_COMPLETIONS_LOG_MONGO

    if not CHAT_COMPLETIONS_LOG_MONGO:
        return

    _status = status or "ok"
    _err = (error_message or "") if _status == "error" else None

    def _do_write():
        try:
            from lib.db import mongo_conn

            db = mongo_conn(_MONGO_DB)
            coll = db[_MONGO_COLLECTION]
            tool_calls_for_log = (
                [_safe_serialize(tc) for tc in response_tool_calls]
                if response_tool_calls
                else []
            )
            _request_body = _trim_request_body(request_body, response_usage)
            doc = {
                "request_id": request_id or "",
                "created_at": time.time(),
                "model": model or "",
                "status": _status,
                "elapsed": round(elapsed, 3),
                "ttft": round(ttft, 3) if ttft is not None else None,
                "request": _safe_serialize(_request_body),
                "response": {
                    "content": response_content or "",
                    "reasoning": response_reasoning,
                    "usage": response_usage,
                    "tool_calls_count": (
                        len(response_tool_calls) if response_tool_calls else 0
                    ),
                    "tool_calls": tool_calls_for_log,
                    "images_metadata": response_images or [],
                    "images_count": len(response_images) if response_images else 0,
                },
            }
            if provider:
                doc["provider"] = provider
            if preset:
                doc["preset"] = preset
            if _err is not None:
                doc["error_message"] = _err
            if user_id:
                doc["user_id"] = user_id
            if generation_id:
                doc["generation_id"] = generation_id
            coll.insert_one(doc)
        except Exception as e:
            logger.warning(
                "chat_completion_log mongo write failed: %s", e, exc_info=True
            )

    threading.Thread(target=_do_write, daemon=True).start()
