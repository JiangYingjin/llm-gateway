"""Write raw stream events to MongoDB."""
import logging, threading
from ..db import mongo_db
from ..settings import CHAT_RAW_STREAM_LOG_MONGO

logger = logging.getLogger(__name__)
MONGO_DB = "default"
MONGO_COL = "chat_raw_stream_logs"


def _write(model="", request_body=None, model_name="", status_code=0, raw_events=None, error_message="", request_id=""):
    if not CHAT_RAW_STREAM_LOG_MONGO:
        return
    try:
        db = mongo_db(MONGO_DB)
        db[MONGO_COL].insert_one({
            "model": model, "request_body": request_body, "model_name": model_name,
            "status_code": status_code, "raw_events": raw_events, "error_message": error_message,
            "request_id": request_id, "created_at": __import__("datetime").datetime.now().isoformat(),
        })
    except Exception as e:
        logger.warning("stream_log_mongo failed: %s", e, exc_info=True)


def write_async(model="", request_body=None, model_name="", status_code=0, raw_events=None, error_message="", request_id=""):
    threading.Thread(target=_write, args=(model, request_body, model_name, status_code, raw_events, error_message, request_id),
                     daemon=False).start()
