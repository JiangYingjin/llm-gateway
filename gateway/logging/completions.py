"""Write chat completion logs to MongoDB."""
import copy, json, logging, threading, time
from ..db import mongo_db
from ..settings import CHAT_COMPLETIONS_LOG_MONGO

logger = logging.getLogger(__name__)
MONGO_DB = "default"
MONGO_COL = "chat_completion_logs"


def _safe_serialize(obj):
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _safe_serialize(v) for k, v in obj.items()}
    try:
        import json
        return json.loads(json.dumps(obj, default=str))
    except Exception:
        return str(obj)


_PROMPT_TOKENS_TRIM_THRESHOLD = 10000
_BYTES_TRIM_THRESHOLD = 200 * 1024  # 200KB：token 少但体积超大（如 base64 图片）也触发瘦身


def _estimate_prompt_tokens(request_body: dict) -> int:
    """估算请求体的 prompt token 数，作为瘦身阈值判断。优先 tiktoken，缺失时字符级近似。"""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        return len(json.dumps(request_body, ensure_ascii=False)) // 3
    total = 0
    for msg in request_body.get("messages", []):
        content = msg.get("content")
        if content and isinstance(content, str):
            total += len(enc.encode(content, disallowed_special=()))
        for call in (msg.get("tool_calls") or []):
            args = (call.get("function") or {}).get("arguments", "")
            if isinstance(args, str):
                total += len(enc.encode(args, disallowed_special=()))
    tools = request_body.get("tools")
    if tools:
        total += len(enc.encode(json.dumps(tools), disallowed_special=()))
    return total


_BASE64_IMAGE_REPLACEMENT = "[base64 image omitted]"


def _strip_base64_images_from_messages(request_body: dict) -> dict:
    """把 messages 中 content 列表里的 base64 image_url 替换为简短文本，防止超大图片入库。"""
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
                    if isinstance(url, str) and url.startswith("data:") and url.count(",") == 1:
                        part["type"] = "text"
                        part["text"] = _BASE64_IMAGE_REPLACEMENT
                        part.pop("image_url", None)
                        had_b64 = True
            if had_b64:
                msg["_had_base64_images"] = True
    return cleaned


def _trim_request_body(request_body: dict, response_usage: dict | None) -> dict:
    """大请求瘦身：prompt_tokens >= 10000 或序列化体积 > 200KB 时裁剪 request body 以节省存储。

    规则（与 Django 版一致）：
    - tools 数组 → 替换为 tools_count: int
    - messages 从后往前保留到倒数第一个 role=user（含），之前的舍弃
    - 再只保留 [倒数第一个 user, 倒数第一个 assistant 至末尾]，中间大量轮次丢弃
    - base64 图片替换为 [base64 image omitted]
    - 其余顶层字段（model, stream, max_tokens, temperature 等）完整保留

    字节阈值兜底：base64 图片等场景 token 数少但体积可达数 MB，按 token 阈值漏判，
    故序列化体积 > 200KB 时至少替换 base64 图片与 tools（不动消息结构，保留可读性）。
    """
    prompt_tokens = (response_usage or {}).get("prompt_tokens", 0) or 0
    if not prompt_tokens:
        prompt_tokens = _estimate_prompt_tokens(request_body)
    if prompt_tokens >= _PROMPT_TOKENS_TRIM_THRESHOLD:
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
        return _strip_base64_images_from_messages(trimmed)
    if len(json.dumps(request_body, ensure_ascii=False)) > _BYTES_TRIM_THRESHOLD:
        cleaned = dict(request_body)
        tools = request_body.get("tools")
        if tools is not None:
            cleaned["tools_count"] = len(tools)
            cleaned.pop("tools", None)
        return _strip_base64_images_from_messages(cleaned)
    return request_body


def _write(request_id, model, request_body, response_content, response_reasoning, response_usage,
           response_tool_calls, response_images, elapsed, ttft, status,
           provider, preset, user_id, error_message, generation_id, leaf_model="",
           requested_protocol="", leaf_protocol="", conversion_mode="native",
           conversion_loss=None, upstream_provider="", route_reason="", attempts=None,
           failover_count=0, termination="", transport="", client_surface=""):
    if not CHAT_COMPLETIONS_LOG_MONGO:
        return
    try:
        db = mongo_db(MONGO_DB)
        col = db[MONGO_COL]
        _request_body = _trim_request_body(request_body, response_usage)
        doc = {
            "request_id": request_id, "model": model, "leaf_model": leaf_model or None,
            "request": _safe_serialize(_request_body),
            "response": {
                "content": response_content,
                "reasoning": response_reasoning,
                "usage": response_usage,
                "tool_calls": response_tool_calls,
                "tool_calls_count": len(response_tool_calls) if response_tool_calls else 0,
                "images_metadata": response_images or [],
                "images_count": len(response_images) if response_images else 0,
            },
            "elapsed": round(elapsed, 3) if elapsed else None,
            "ttft": round(ttft, 3) if ttft else None,
            "status": status, "protocol": provider, "preset": preset,
            "upstream_provider": upstream_provider or None,
            "route_reason": route_reason or None,
            "user_id": user_id, "generation_id": generation_id,
            "requested_protocol": requested_protocol or None,
            "leaf_protocol": leaf_protocol or provider or None,
            "conversion_mode": conversion_mode or "native",
            "conversion_loss": list(conversion_loss or []),
            "attempts_recorded": attempts is not None,
            "failover_count": int(failover_count or 0),
            "created_at": time.time(),
        }
        if attempts and (len(attempts) > 1 or failover_count):
            # 仅多 attempt 时存完整链路；单次请求由查询端合成一条摘要，控制日常文档体积。
            doc["attempts"] = attempts
        if termination:
            doc["termination"] = termination
        if transport:
            doc["transport"] = transport
        if client_surface:
            doc["client_surface"] = client_surface
        if error_message:
            doc["error_message"] = error_message
        col.insert_one(doc)
    except Exception as e:
        logger.warning("chat_log_mongo failed: %s", e, exc_info=True)


def write_async(request_id="", model="", request_body=None, response_content="", response_reasoning="",
                response_usage=None, response_tool_calls=None, response_images=None,
                elapsed=0.0, ttft=None, status="ok", provider="", preset="",
                user_id=None, error_message=None, generation_id=None, leaf_model="",
                requested_protocol="", leaf_protocol="", conversion_mode="native",
                conversion_loss=None, upstream_provider="", route_reason="", attempts=None,
                failover_count=0, termination="", transport="", client_surface=""):
    # 先拷贝：日志在后台线程写，调用方的生命周期对象随后可能被复用或释放。
    attempts_snapshot = copy.deepcopy(attempts) if attempts is not None else None
    threading.Thread(target=_write, args=(request_id, model, request_body, response_content,
                                           response_reasoning, response_usage, response_tool_calls,
                                           response_images, elapsed, ttft, status,
                                           provider, preset, user_id, error_message, generation_id, leaf_model,
                                           requested_protocol, leaf_protocol, conversion_mode, conversion_loss,
                                           upstream_provider, route_reason, attempts_snapshot,
                                           failover_count, termination, transport, client_surface),
                     daemon=True).start()
