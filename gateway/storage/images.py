"""Save images to MongoDB."""
import base64, io, logging, threading, time
from ..db import mongo_db
from PIL import Image

logger = logging.getLogger(__name__)


def _save(request_id, images):
    if not images:
        return
    try:
        db = mongo_db("default")
        col = db["chat_images"]

        class _idx:
            def __init__(self): self.n = 0

        c = _idx()
        for img in images:
            if not isinstance(img, dict):
                continue
            url = img.get("image_url", {}).get("url", "")
            if not url.startswith("data:"):
                continue
            try:
                _, b64 = url.split(",", 1)
                raw = base64.b64decode(b64)
                pil = Image.open(io.BytesIO(raw))
                fmt = pil.format or "PNG"
                doc = {
                    "request_id": request_id,
                    "image_index": c.n,
                    "format": fmt,
                    "mime_type": f"image/{fmt.lower()}",
                    "width": pil.width,
                    "height": pil.height,
                    "size_chars": len(url),
                    "data": raw,
                    "created_at": time.time(),
                }
                col.insert_one(doc)
                c.n += 1
            except Exception as e:
                logger.warning("save_image failed: %s", e)
    except Exception as e:
        logger.warning("save_images failed: %s", e, exc_info=True)


def save_async(request_id, images):
    threading.Thread(target=_save, args=(request_id, images), daemon=True).start()


def get_images_by_request_id(request_id):
    try:
        db = mongo_db("default")
        return list(db["chat_images"].find({"request_id": request_id}))
    except Exception:
        return []
