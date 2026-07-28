"""Save images to MongoDB."""
import base64, io, logging, threading, time
from PIL import Image
from ..db import mongo_db

logger = logging.getLogger(__name__)


def _extract_mime_type(url: str) -> str:
    try:
        meta = url.split(";", 1)[0] if ";" in url else ""
        return meta[len("data:"):] if meta.startswith("data:") else "image/png"
    except Exception:
        return "image/png"


def _save(request_id, images):
    if not images:
        return
    try:
        db = mongo_db("default")
        col = db["chat_images"]
        docs = []
        for idx, img in enumerate(images):
            if not isinstance(img, dict):
                continue
            url = img.get("image_url", {}).get("url", "")
            if not url.startswith("data:"):
                continue
            try:
                _, b64_data = url.split(",", 1)
                raw = base64.b64decode(b64_data)
                pil = Image.open(io.BytesIO(raw))
                docs.append({
                    "request_id": request_id,
                    "image_index": idx,
                    "base64": url,
                    "mime_type": _extract_mime_type(url),
                    "format": pil.format or "PNG",
                    "width": pil.width,
                    "height": pil.height,
                    "created_at": time.time(),
                })
            except Exception as e:
                logger.warning("save_image failed: %s", e)
        if docs:
            col.insert_many(docs, ordered=False)
    except Exception as e:
        logger.warning("chat_images save failed: %s", e, exc_info=True)


def save_async(request_id, images):
    threading.Thread(target=_save, args=(request_id, images), daemon=True).start()


def get_images_by_request_id(request_id):
    try:
        db = mongo_db("default")
        return list(db["chat_images"].find(
            {"request_id": request_id},
            {"_id": 0, "base64": 1, "mime_type": 1, "width": 1, "height": 1, "image_index": 1},
        ).sort("image_index", 1))
    except Exception as e:
        logger.warning("chat_images query failed: %s", e)
        return []
