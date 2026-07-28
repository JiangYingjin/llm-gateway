"""Write chat completion logs to MongoDB."""
import logging, threading, time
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


def _write(request_id, model, request_body, response_content, response_reasoning, response_usage,
           response_tool_calls, response_images, elapsed, ttft, status,
           provider, preset, user_id, error_message, generation_id):
    if not CHAT_COMPLETIONS_LOG_MONGO:
        return
    try:
        db = mongo_db(MONGO_DB)
        col = db[MONGO_COL]
        doc = {
            "request_id": request_id, "model": model,
            "request": _safe_serialize(request_body),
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
            "status": status, "provider": provider, "preset": preset,
            "user_id": user_id, "generation_id": generation_id,
            "created_at": time.time(),
        }
        if error_message:
            doc["error_message"] = error_message
        col.insert_one(doc)
    except Exception as e:
        logger.warning("chat_log_mongo failed: %s", e, exc_info=True)


def write_async(request_id="", model="", request_body=None, response_content="", response_reasoning="",
                response_usage=None, response_tool_calls=None, response_images=None,
                elapsed=0.0, ttft=None, status="ok", provider="", preset="",
                user_id=None, error_message=None, generation_id=None):
    threading.Thread(target=_write, args=(request_id, model, request_body, response_content,
                                           response_reasoning, response_usage, response_tool_calls,
                                           response_images, elapsed, ttft, status,
                                           provider, preset, user_id, error_message, generation_id),
                     daemon=True).start()
