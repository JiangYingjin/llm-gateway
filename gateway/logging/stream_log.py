"""Write raw stream events to MongoDB."""
import logging, threading
from ..db import mongo_db
from ..settings import CHAT_RAW_STREAM_LOG_MONGO

logger = logging.getLogger(__name__)
MONGO_DB = "default"
MONGO_COL = "chat_raw_stream_logs"


def _write(provider="", model="", upstream_url="", request_body=None, status_code=0, raw_events=None, error_message="", request_id="", stream_type=""):
    if not CHAT_RAW_STREAM_LOG_MONGO:
        return
    try:
        doc = {
            "provider": provider, "model": model, "upstream_url": upstream_url,
            "request_body": request_body, "status_code": status_code,
            "raw_events": raw_events,
            "created_at": __import__("datetime").datetime.now(datetime.UTC).isoformat(),
            "request_id": request_id,
        }
        if error_message:
            doc["error_message"] = error_message
        if stream_type:
            doc["stream_type"] = stream_type
        db = mongo_db(MONGO_DB)
        db[MONGO_COL].insert_one(doc)
    except Exception as e:
        logger.warning("stream_log_mongo failed: %s", e, exc_info=True)


def write_async(provider="", model="", upstream_url="", request_body=None, status_code=0, raw_events=None, error_message="", request_id="", stream_type=""):
    threading.Thread(target=_write, args=(provider, model, upstream_url, request_body, status_code, raw_events, error_message, request_id, stream_type),
                     daemon=False).start()
