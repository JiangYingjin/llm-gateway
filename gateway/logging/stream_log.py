"""Write raw stream events to MongoDB.

⚠️ created_at 必须写 BSON Date，不能写 float（time.time()）。

MongoDB 的 TTL 索引只对 BSON Date 类型生效。本集合的 created_at_1 索引带
expireAfterSeconds=7200（2 小时），若写入 float 时间戳，这些文档对 TTL 索引完全隐形，
永远不会被清理 —— 2026-11-10 排查发现集合因此累积到 41.8 GB / 5.7 万条，最早数据停在
2026-07-28，TTL 从未生效。修复见本文件 created_at 写法；修改前请勿回退为 time.time()。
"""
import datetime
import logging
import threading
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
            # BSON Date（不能是 float）：TTL 索引只对 Date 生效，见文件头说明
            "created_at": datetime.datetime.now(datetime.timezone.utc),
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
