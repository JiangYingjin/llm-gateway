"""各 provider（OpenRouter/Gemini/Ark）上游原始流统一写入 MongoDB，用于按 request_id 统一排查。

库/集合：default.chat_raw_stream_logs（与 chat_completion_logs 命名对齐）。

写入策略：
- 仅在 config.CHAT_RAW_STREAM_LOG_MONGO=True 时写入。
- 每次上游请求对应一条文档，包含：
  - request_id、provider、model、upstream_url、status_code
  - request（上游请求 payload，经安全序列化）
  - raw_events：按顺序的原始事件列表（各 provider 格式不同，见提案）
  - error_message、stream_type（可选）
"""

from __future__ import annotations

import datetime
import json
import logging
import threading
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_MONGO_DB = "default"
_MONGO_COLLECTION = "chat_raw_stream_logs"


def _safe_serialize(obj: Any) -> Any:
    """转为可 JSON 序列化、适合 MongoDB 的结构；若序列化失败则返回占位。"""
    try:
        json.dumps(obj, ensure_ascii=False)
        return obj
    except (TypeError, ValueError):
        return {"_serialize_error": str(type(obj))}


def write_async(
    provider: str,
    request_id: str | None,
    model: str,
    upstream_url: str,
    request_body: Dict[str, Any],
    status_code: int,
    raw_events: List[Any],
    *,
    error_message: str | None = None,
    stream_type: str | None = None,
) -> None:
    """在后台线程写入一条上游原始流日志到 MongoDB。

    provider: openrouter / gemini / ark
    upstream_url: 上游请求 URL 或端点描述（如 genai.generate_content_stream）
    stream_type: 仅 Ark 可选，chat 或 responses
    """
    from ..config import CHAT_RAW_STREAM_LOG_MONGO

    if not CHAT_RAW_STREAM_LOG_MONGO:
        return

    _provider = (provider or "").strip().lower()
    _rid = (request_id or "").strip()
    _model = model or ""
    _status = int(status_code)
    _err = (error_message or "").strip() or None
    _stream_type = (stream_type or "").strip() or None

    def _do_write() -> None:
        try:
            from lib.db import mongo_conn

            db = mongo_conn(_MONGO_DB)
            coll = db[_MONGO_COLLECTION]
            doc = {
                "request_id": _rid,
                "created_at": datetime.datetime.now(datetime.timezone.utc),
                "provider": _provider,
                "model": _model,
                "upstream_url": upstream_url,
                "status_code": _status,
                "request": _safe_serialize(request_body),
                "raw_events": [_safe_serialize(ev) for ev in (raw_events or [])],
            }
            if _err is not None:
                doc["error_message"] = _err
            if _stream_type is not None:
                doc["stream_type"] = _stream_type
            coll.insert_one(doc)
        except Exception as e:  # pragma: no cover - 日志失败不阻断主流程
            logger.warning(
                "chat_raw_stream_log mongo write failed: %s", e, exc_info=True
            )

    threading.Thread(target=_do_write, daemon=True).start()
