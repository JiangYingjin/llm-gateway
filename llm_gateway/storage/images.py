"""Save and query generated images in default.chat_images collection.

Document:
{
  _id: ObjectId,
  request_id: str,
  image_index: int,
  base64: str,       # full data:image/...;base64,... string
  mime_type: str,
  format: str,
  size_chars: int,
  created_at: datetime  # BSON Date, TTL 3mo
}
"""
from __future__ import annotations

import base64
import datetime
import io
import logging
import threading
from typing import Any, List, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

_MONGO_DB = "default"
_MONGO_COLLECTION = "chat_images"


def _extract_mime_type(url: str) -> str:
    """Extract MIME type from data: URL; default to image/png."""
    if url.startswith("data:") and ";" in url:
        return url.split(";", 1)[0][5:] or "image/png"
    return "image/png"


def _extract_format(url: str) -> str:
    """Extract format from data: URL; default to png."""
    if url.startswith("data:") and ";" in url:
        return url.split(";", 1)[0].split("/")[-1] or "png"
    return "png"


def _decode_base64_image(url: str) -> Tuple[int, int] | None:
    """Decode base64 data URL and return (width, height) via PIL."""
    try:
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
        return img.size
    except Exception:
        return None


def save_async(request_id: str, images: List[Any]) -> None:
    """Save base64 images to chat_images in background thread."""
    if not request_id or not images:
        return

    def _do_write() -> None:
        try:
            from lib.db import mongo_conn
            db = mongo_conn(_MONGO_DB)
            coll = db[_MONGO_COLLECTION]
            now = datetime.datetime.now(datetime.timezone.utc)
            docs = []
            for idx, img in enumerate(images):
                if not isinstance(img, dict):
                    continue
                iu = img.get("image_url") or {}
                url = iu.get("url", "")
                if not url.startswith("data:"):
                    continue
                wh = _decode_base64_image(url)
                w, h = wh if wh else (None, None)
                docs.append({
                    "request_id": request_id,
                    "image_index": idx,
                    "base64": url,
                    "mime_type": _extract_mime_type(url),
                    "format": _extract_format(url),
                    "size_chars": len(url),
                    "width": w,
                    "height": h,
                    "created_at": now,
                })
            if docs:
                coll.insert_many(docs, ordered=False)
        except Exception as e:
            logger.warning("chat_images save failed: %s", e, exc_info=True)

    threading.Thread(target=_do_write, daemon=True).start()


def get_images_by_request_id(request_id: str) -> List[dict]:
    """Query all images for a given request_id, sorted by image_index."""
    if not request_id:
        return []
    try:
        from lib.db import mongo_conn
        db = mongo_conn(_MONGO_DB)
        coll = db[_MONGO_COLLECTION]
        cursor = coll.find(
            {"request_id": request_id},
            {"_id": 0, "base64": 1, "mime_type": 1, "format": 1, "image_index": 1, "width": 1, "height": 1},
        ).sort("image_index", 1)
        return list(cursor)
    except Exception as e:
        logger.warning("chat_images query failed: %s", e)
        return []
