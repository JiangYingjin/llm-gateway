"""请求体图片体积治理：超限前自动降采样，避免上游 413。

背景：OpenAI 兼容上游对请求体有 8 MiB 硬限制（``8388608 bytes``）。ZCode 等 agent
客户端会把工具读到的截图以 base64 data URL 内嵌进 messages，几张大图即超限，上游
直接 413，网关无法靠重试或换通道解决。

策略：
- 仅在请求体超过 ``trigger_bytes`` 时触发；未超限请求零改动（不影响 prompt cache）。
- 按图片原始体积比例分配目标预算；长边优先限到 2048（OpenAI 视觉输入本身会缩放，
  更大分辨率不带来有效信息），不够再降质量/尺寸。
- 只处理 ``image_url`` / ``input_image`` 的 base64 data URL；外链 URL、动图、解码
  失败一律原样保留。
- 任何异常都回退原消息，绝不因压缩失败阻塞请求。
- 返回压缩报告，由调用方写入 chat_completion_logs（``_gateway_image_compression``）。
"""

from __future__ import annotations

import base64
import io
import logging

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# 上游硬限 8388608 bytes；目标留约 25% 余量，覆盖 JSON 转义与客户端序列化差异。
TRIGGER_BYTES = 7 * 1024 * 1024
TARGET_BYTES = 6 * 1024 * 1024
UPSTREAM_BODY_LIMIT = 8 * 1024 * 1024
# 单张图最低配额（base64 字符）：低于此再压已无意义。
MIN_IMAGE_BUDGET_CHARS = 96 * 1024
# 防解压炸弹（Pillow 默认亦为约 89MP）。
MAX_DECODE_PIXELS = 80_000_000

# (长边上限, JPEG 质量)。顺序即优先级：先保分辨率，再降质量。
# 768/512 是极端兜底（图多、预算被摊薄时）；到 512 文字基本不可读，不再继续降。
_CANDIDATES = (
    (2048, 88),
    (2048, 82),
    (1568, 85),
    (1568, 78),
    (1280, 82),
    (1024, 75),
    (768, 70),
    (512, 65),
)


def _image_slots(messages) -> list[tuple[dict, str]]:
    """收集消息里的 base64 图片 part。返回 [(part, data_url)]。"""
    slots: list[tuple[dict, str]] = []
    if not isinstance(messages, list):
        return slots
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in ("image_url", "input_image"):
                continue
            ref = part.get("image_url")
            if isinstance(ref, dict):
                url = ref.get("url")
            elif isinstance(ref, str):
                url = ref
            else:
                url = part.get("url")
            if isinstance(url, str) and url.startswith("data:") and url.count(",") == 1:
                slots.append((part, url))
    return slots


def _replace_url(part: dict, url: str) -> None:
    """按原 part 结构回填 data URL（兼容 dict / str / url 三种写法）。"""
    ref = part.get("image_url")
    if isinstance(ref, dict):
        ref["url"] = url
    elif isinstance(ref, str):
        part["image_url"] = url
    else:
        part["url"] = url


def _has_alpha(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)


def _flatten(img: Image.Image) -> Image.Image:
    """透明图铺白底，避免转 JPEG 后透明区域变黑。"""
    rgba = img.convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[-1])
    return bg


def _encode(img: Image.Image, max_side: int, quality: int, alpha: bool) -> tuple[bytes, str, int, int]:
    """按最长边上限缩放并编码；alpha 图输出 PNG，其余输出 JPEG。"""
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h) or 1))
    out = img
    if scale < 1.0:
        out = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    if alpha:
        out.save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png", out.width, out.height
    out.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return buf.getvalue(), "image/jpeg", out.width, out.height


def _compress_one(raw: bytes, quota_chars: int) -> tuple[str | None, dict]:
    """把单张图压到 quota_chars（base64 字符）以内；失败返回 (None, info)。"""
    info: dict = {}
    try:
        img = Image.open(io.BytesIO(raw))
        w0, h0 = img.size
        if w0 * h0 > MAX_DECODE_PIXELS:
            return None, {"skipped": f"too_many_pixels:{w0}x{h0}"}
        info.update(from_bytes=len(raw), from_width=w0, from_height=h0)
        img.load()
        if getattr(img, "is_animated", False):
            return None, {**info, "skipped": "animated"}
        img = ImageOps.exif_transpose(img)
        alpha = _has_alpha(img)

        best: tuple[bytes, str, int, int] | None = None
        for max_side, quality in _CANDIDATES:
            data, mime, ow, oh = _encode(img, max_side, quality, alpha)
            # alpha 图的 PNG 压不进配额时，退化到白底 JPEG（取更小者）。
            if alpha and len(data) * 4 > quota_chars * 3:
                d2, m2, w2, h2 = _encode(_flatten(img), max_side, quality, False)
                if len(d2) < len(data):
                    data, mime, ow, oh = d2, m2, w2, h2
            best = (data, mime, ow, oh)
            if len(data) * 4 <= quota_chars * 3:
                break
        else:
            # 最低档（512 长边/q65）仍超配额：压无可压，交由上层判断是否仍超限。
            info["exhausted"] = True
        if best is None:
            return None, {**info, "skipped": "encode_failed"}

        data, mime, ow, oh = best
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        info.update(to_bytes=len(data), to_width=ow, to_height=oh, mime=mime, alpha=alpha)
        return url, info
    except Exception as e:  # 坏图/超大图/编码异常均回退原图
        return None, {**info, "skipped": f"error:{type(e).__name__}"}


def shrink_images_in_messages(
    messages: list,
    body_bytes: int,
    *,
    trigger_bytes: int = TRIGGER_BYTES,
    target_bytes: int = TARGET_BYTES,
) -> tuple[list, dict | None]:
    """按预算压缩 messages 中的 base64 图片（原地修改 part）。

    返回 (messages, report)；未触发/无图时 report 为 None。
    """
    slots = _image_slots(messages)
    if not slots or body_bytes <= trigger_bytes:
        return messages, None

    image_chars_before = sum(len(url) for _, url in slots)
    non_image_bytes = max(0, body_bytes - image_chars_before)
    budget_chars = target_bytes - non_image_bytes
    report: dict = {
        "triggered": True,
        "body_bytes_before": body_bytes,
        "image_parts": len(slots),
        "image_chars_before": image_chars_before,
        "budget_chars": max(0, budget_chars),
    }
    if budget_chars < MIN_IMAGE_BUDGET_CHARS:
        report["skipped"] = "non_image_body_too_large"
        return messages, report

    # 同一张图可能在多轮消息里重复出现：按唯一 URL 分组，只压一次、只占一份预算。
    unique: dict[str, list[dict]] = {}
    for part, url in slots:
        unique.setdefault(url, []).append(part)
    items = list(unique.items())
    total_weight = sum(len(url) for url, _ in items) or 1

    details: list[dict] = []
    changed = 0
    for idx, (url, parts) in enumerate(items):
        quota = max(MIN_IMAGE_BUDGET_CHARS, int(budget_chars * len(url) / total_weight))
        if len(url) <= quota:
            details.append({"index": idx, "occurrences": len(parts), "skipped": "within_budget"})
            continue
        try:
            raw = base64.b64decode(url.split(",", 1)[1])
        except Exception:
            details.append({"index": idx, "occurrences": len(parts), "skipped": "bad_base64"})
            continue
        new_url, info = _compress_one(raw, quota)
        info.update(index=idx, occurrences=len(parts))
        if new_url and len(new_url) < len(url):
            for part in parts:
                _replace_url(part, new_url)
            info["changed"] = True
            changed += 1
        else:
            info["changed"] = False
        details.append(info)

    image_chars_after = sum(len(url) for _, url in _image_slots(messages))
    after_estimate = non_image_bytes + image_chars_after
    report.update(
        image_chars_after=image_chars_after,
        body_bytes_after_estimate=after_estimate,
        compressed_images=changed,
        images=details,
    )
    if after_estimate > UPSTREAM_BODY_LIMIT:
        report["still_over_limit"] = True
    return messages, report
