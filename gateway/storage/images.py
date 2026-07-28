"""Save images to MongoDB."""
import logging, threading, base64, io, os
from ..db import mongo_db
from PIL import Image

logger = logging.getLogger(__name__)


def _save(request_id, images):
    if not images:
        return
    try:
        db = mongo_db("default")
        col = db["chat_images"]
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
                bio = io.BytesIO()
                pil.save(bio, format=fmt)
                doc = {"request_id": request_id, "format": fmt, "width": pil.width, "height": pil.height,
                       "data": bio.getvalue(), "created_at": __import__("datetime").datetime.now().isoformat()}
                col.insert_one(doc)
            except Exception as e:
                logger.warning("save_image failed: %s", e)
    except Exception as e:
        logger.warning("save_images failed: %s", e, exc_info=True)


def save_async(request_id, images):
    threading.Thread(target=_save, args=(request_id, images), daemon=False).start()
