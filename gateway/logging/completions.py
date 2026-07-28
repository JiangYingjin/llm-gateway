"""Write chat completion logs to MongoDB."""
import logging, threading
from ..db import mongo_db
from ..settings import CHAT_COMPLETIONS_LOG_MONGO

logger = logging.getLogger(__name__)
MONGO_DB = "default"
MONGO_COL = "chat_completion_logs"


def _write(request_id, model, request_body, response_content, response_reasoning, response_usage,
           response_tool_calls, response_images, elapsed, ttft, status,
           provider, preset, user_id, error_message, generation_id):
    if not CHAT_COMPLETIONS_LOG_MONGO:
        return
    try:
        db = mongo_db(MONGO_DB)
        col = db[MONGO_COL]
        doc = {
            "request_id": request_id, "model": model, "request_body": request_body,
            "response_content": response_content, "response_reasoning": response_reasoning,
            "response_usage": response_usage, "response_tool_calls": response_tool_calls,
            "response_images": response_images, "elapsed": elapsed, "ttft": ttft,
            "status": status, "provider": provider, "preset": preset,
            "user_id": user_id, "error_message": error_message, "generation_id": generation_id,
            "created_at": __import__("datetime").datetime.now().isoformat(),
        }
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
                     daemon=False).start()
