"""请求体图片体积治理：分辨率硬限 + 按轮次分级压缩，避免上游 413。

背景（2026-11-26 实测）：8 MiB（8388608 bytes）是 OpenRouter 对**带 Content-Encoding
的请求**在解压后的体积上限；未压缩（identity）请求可到约 30 MiB。因此真正的约束是
「控制请求体大小以降低 TTFT」，而不是「上游只收 8 MiB 原始字节」。

策略：
- 分辨率硬限：任何图片长边 > 2048 一律降采样，4K 永远不进入请求体（与 body 大小无关）。
- 按图片最后出现的轮次分级：
  * hot（当前轮）：保 2048/q88，单图上限 2 MiB，绝不先压新图；
  * warm（上一轮）：1568/q82；
  * history（更早）：1024/q70 起步，预算不足继续降到 256，历史图激进压缩。
- 预算只用于「是否原样保留」与「history 分多少」，不再让历史图挤占新图配额。
- 只处理 ``image_url`` / ``input_image`` 的 base64 data URL；外链 URL、动图、解码
  失败一律原样保留。
- 压缩结果按 (原图 sha256, profile, 配额桶) 做两级缓存：进程内 LRU（64 MiB 硬上限）
  + 磁盘持久缓存（默认 2 GiB / 7 天，`/var/cache/llm-gateway/images`）。
- 任何异常都回退原消息，绝不因压缩失败阻塞请求。
- 返回压缩报告，由调用方写入 chat_completion_logs（``_gateway_image_compression``）。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
from collections import OrderedDict

from PIL import Image, ImageOps

from .request_limits import (
    HISTORY_IMAGE_MAX_BYTES,
    HISTORY_IMAGE_MIN_CHARS,
    HOT_IMAGE_MAX_BYTES,
    HOT_IMAGE_TOTAL_CAP_BYTES,
    IMAGE_BUDGET_TARGET_BYTES,
    IMAGE_BUDGET_TRIGGER_BYTES,
    MAX_IMAGE_SIDE,
    OPENROUTER_COMPRESSED_BODY_LIMIT,
    OPENROUTER_RAW_BODY_LIMIT,
    WARM_IMAGE_MAX_BYTES,
)

logger = logging.getLogger(__name__)

# 兼容旧引用；真正的策略常量在 request_limits.py。
TRIGGER_BYTES = IMAGE_BUDGET_TRIGGER_BYTES
TARGET_BYTES = IMAGE_BUDGET_TARGET_BYTES
UPSTREAM_BODY_LIMIT = OPENROUTER_COMPRESSED_BODY_LIMIT
MIN_IMAGE_BUDGET_CHARS = HISTORY_IMAGE_MIN_CHARS
# 防解压炸弹（Pillow 默认亦为约 89MP）。
MAX_DECODE_PIXELS = 80_000_000

# 一级缓存（进程内 LRU）：key=(sha256, profile, quota 桶)，value=(data_url, info)。
# 64 MiB 硬上限 + LRU 淘汰，不会随请求无限增长；命中时完全跳过解码与编码。
_RESULT_CACHE_MAX_BYTES = 64 * 1024 * 1024
_RESULT_CACHE_MAX_ITEMS = 128
_QUOTA_BUCKET = 128 * 1024
_CACHE_VERSION = "v2"
_result_cache: "OrderedDict[tuple[str, str, int], tuple[str, dict]]" = OrderedDict()
_result_cache_bytes = 0
_result_cache_lock = threading.Lock()

# 二级缓存（磁盘，跨重启/跨蓝绿实例）：内容寻址，JSON 存 data URL + 元信息。
# 2 GiB / 7 天上限，按 mtime LRU 清理；目录权限 0700（截图可能含敏感信息）。
_DISK_CACHE_DIR = os.environ.get("LLM_GATEWAY_IMAGE_CACHE_DIR", "/var/cache/llm-gateway/images")
_DISK_CACHE_MAX_BYTES = int(os.environ.get("LLM_GATEWAY_IMAGE_CACHE_MAX_BYTES", 2 * 1024**3))
_DISK_CACHE_TTL_SECONDS = int(os.environ.get("LLM_GATEWAY_IMAGE_CACHE_TTL_SECONDS", 7 * 86400))
_disk_writes = 0

# (长边上限, JPEG 质量)。顺序即优先级：先保分辨率，再降质量。
# hot：当前轮新图，最低到 1024/q80，不允许一上来就被压糊。
# warm：上一轮，允许中等压缩。
# history：更早的图，激进压缩（512 以下文字基本不可读，但优于整单 413）。
_CANDIDATES_HOT = (
    (2048, 88),
    (2048, 85),
    (1760, 86),
    (1568, 85),
    (1568, 82),
    (1280, 82),
    (1024, 80),
)
_CANDIDATES_WARM = (
    (1568, 82),
    (1568, 78),
    (1280, 80),
    (1280, 75),
    (1024, 72),
    (768, 68),
)
_CANDIDATES_HISTORY = (
    (1024, 70),
    (1024, 65),
    (768, 65),
    (768, 60),
    (512, 60),
    (512, 55),
    (384, 55),
    (256, 55),
)
_CANDIDATES_BY_PROFILE = {
    "hot": _CANDIDATES_HOT,
    "warm": _CANDIDATES_WARM,
    "history": _CANDIDATES_HISTORY,
}
# 兼容旧引用（默认走 history 阶梯）。
_CANDIDATES = _CANDIDATES_HISTORY


def _cache_lookup(key: tuple[str, str, int]):
    with _result_cache_lock:
        hit = _result_cache.get(key)
        if hit is not None:
            _result_cache.move_to_end(key)
        return hit


def _cache_store(key: tuple[str, str, int], url: str, info: dict) -> None:
    global _result_cache_bytes
    with _result_cache_lock:
        if key in _result_cache:
            return
        _result_cache[key] = (url, dict(info))
        _result_cache_bytes += len(url)
        while _result_cache and (
            _result_cache_bytes > _RESULT_CACHE_MAX_BYTES
            or len(_result_cache) > _RESULT_CACHE_MAX_ITEMS
        ):
            _, (old_url, _) = _result_cache.popitem(last=False)
            _result_cache_bytes -= len(old_url)


def clear_result_cache() -> None:
    """测试/运维用：清空进程内缓存（磁盘缓存保留）。"""
    global _result_cache_bytes
    with _result_cache_lock:
        _result_cache.clear()
        _result_cache_bytes = 0


def _disk_path(key: tuple[str, str, int]) -> str:
    digest, profile, bucket = key
    return os.path.join(
        _DISK_CACHE_DIR, digest[:2], f"{digest}.{_CACHE_VERSION}.{profile}.{bucket}.json"
    )


def _disk_lookup(key: tuple[str, str, int]):
    """磁盘缓存读取；坏文件静默删除并回退重新压缩。"""
    path = _disk_path(key)
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        url = obj.get("url")
        if not isinstance(url, str) or not url.startswith("data:"):
            raise ValueError("bad cache entry")
        return url, obj.get("info") or {}
    except FileNotFoundError:
        return None
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        return None


def _disk_store(key: tuple[str, str, int], url: str, info: dict) -> None:
    """原子写入磁盘缓存；IO 异常只降级为不缓存，不影响请求。"""
    global _disk_writes
    path = _disk_path(key)
    tmp = None
    try:
        parent = os.path.dirname(path)
        os.makedirs(parent, exist_ok=True)
        # 截图可能含敏感信息：缓存目录与文件仅属主可读写。
        for d in (parent, _DISK_CACHE_DIR):
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
        tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"url": url, "info": info}, f, ensure_ascii=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return
    _disk_writes += 1
    if _disk_writes % 32 == 0:
        _disk_cleanup()


def _disk_cleanup() -> None:
    """按 TTL + 总容量清理：过期文件先删，超容量再按 mtime 从旧到新淘汰。"""
    now = time.time()
    try:
        files: list[tuple[float, str, int]] = []
        total = 0
        for root, _, names in os.walk(_DISK_CACHE_DIR):
            for name in names:
                if not name.endswith(".json"):
                    continue
                fp = os.path.join(root, name)
                try:
                    st = os.stat(fp)
                except OSError:
                    continue
                if now - st.st_mtime > _DISK_CACHE_TTL_SECONDS:
                    try:
                        os.unlink(fp)
                    except OSError:
                        pass
                    continue
                files.append((st.st_mtime, fp, st.st_size))
                total += st.st_size
        if total <= _DISK_CACHE_MAX_BYTES:
            return
        files.sort()
        for _, fp, size in files:
            if total <= _DISK_CACHE_MAX_BYTES * 0.8:
                break
            try:
                os.unlink(fp)
                total -= size
            except OSError:
                pass
    except Exception:
        logger.debug("image cache cleanup failed", exc_info=True)


def _image_slots(messages) -> list[tuple[int, dict, str]]:
    """收集消息里的 base64 图片 part。返回 [(message_index, part, data_url)]。"""
    slots: list[tuple[int, dict, str]] = []
    if not isinstance(messages, list):
        return slots
    for mi, msg in enumerate(messages):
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
                slots.append((mi, part, url))
    return slots


def has_base64_images(messages) -> bool:
    """快速判断 messages 里是否存在 base64 图片（不做解码/序列化）。"""
    return bool(_image_slots(messages))


# 只解码 base64 前缀读取图片头，避免为了判断 4K 而解码整张大图。
_HEADER_PROBE_CHARS = 256 * 1024


def _probe_size(url: str) -> tuple[int, int] | None:
    """只读图片头获取 (width, height)；失败返回 None（后续按完整数据压缩）。"""
    try:
        b64 = url.split(",", 1)[1]
        head = b64[:_HEADER_PROBE_CHARS]
        head = head[: len(head) - (len(head) % 4)]
        img = Image.open(io.BytesIO(base64.b64decode(head)))
        return img.size
    except Exception:
        return None


def _group_images(messages: list, slots: list[tuple[int, dict, str]]) -> dict[str, dict]:
    """按 data URL 聚合重复图片，并按最后出现位置标记 hot/warm/history。"""
    groups: dict[str, dict] = {}
    for mi, part, url in slots:
        g = groups.get(url)
        if g is None:
            groups[url] = {"parts": [part], "first_idx": mi, "last_idx": mi}
        else:
            g["parts"].append(part)
            g["last_idx"] = max(g["last_idx"], mi)

    user_idxs = [
        i for i, m in enumerate(messages)
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    last_user = user_idxs[-1] if user_idxs else -1
    prev_user = user_idxs[-2] if len(user_idxs) >= 2 else -1
    for url, g in groups.items():
        if last_user >= 0 and g["last_idx"] >= last_user:
            cls = "hot"
        elif prev_user >= 0 and g["last_idx"] >= prev_user:
            cls = "warm"
        else:
            cls = "history"
        g["class"] = cls
        g["size"] = len(url)
        g["dims"] = _probe_size(url)
    return groups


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


def _compress_one(raw: bytes, quota_chars: int, profile: str = "history") -> tuple[str | None, dict]:
    """把单张图压到 quota_chars（base64 字符）以内；失败返回 (None, info)。

    ``profile`` 决定候选档位：hot 保分辨率/质量，history 允许压到 256 兜底。
    """
    info: dict = {"profile": profile}
    try:
        img = Image.open(io.BytesIO(raw))
        w0, h0 = img.size
        if w0 * h0 > MAX_DECODE_PIXELS:
            return None, {**info, "skipped": f"too_many_pixels:{w0}x{h0}"}
        info.update(from_bytes=len(raw), from_width=w0, from_height=h0)
        img.load()
        if getattr(img, "is_animated", False):
            return None, {**info, "skipped": "animated"}
        img = ImageOps.exif_transpose(img)
        alpha = _has_alpha(img)

        candidates = _CANDIDATES_BY_PROFILE.get(profile, _CANDIDATES_HISTORY)
        best: tuple[bytes, str, int, int] | None = None
        for max_side, quality in candidates:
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
            # 最低档仍超配额：压无可压，交由上层判断是否仍超限。
            info["exhausted"] = True
        if best is None:
            return None, {**info, "skipped": "encode_failed"}

        data, mime, ow, oh = best
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        info.update(to_bytes=len(data), to_width=ow, to_height=oh, mime=mime, alpha=alpha)
        return url, info
    except Exception as e:  # 坏图/超大图/编码异常均回退原图
        return None, {**info, "skipped": f"error:{type(e).__name__}"}


def _chars_for_bytes(n: int) -> int:
    """字节 → base64 字符数（×4/3）。"""
    return max(0, int(n * 4 / 3))


_HOT_MAX_CHARS = _chars_for_bytes(HOT_IMAGE_MAX_BYTES)
_HOT_TOTAL_CAP_CHARS = _chars_for_bytes(HOT_IMAGE_TOTAL_CAP_BYTES)
_HOT_MIN_CHARS = 512 * 1024
_WARM_MAX_CHARS = _chars_for_bytes(WARM_IMAGE_MAX_BYTES)
_WARM_MIN_CHARS = 128 * 1024
_HIST_MAX_CHARS = _chars_for_bytes(HISTORY_IMAGE_MAX_BYTES)
_HIST_MIN_CHARS = HISTORY_IMAGE_MIN_CHARS


def _distribute_quotas(items, budget_chars: int, cap_chars: int, floor_chars: int) -> dict[str, int]:
    """按「原始体积封顶后的愿望值」比例分配；预算充足时直接满足愿望值。"""
    desired = {url: min(g["size"], cap_chars) for url, g in items}
    total = sum(desired.values())
    if total <= 0:
        return {}
    if budget_chars >= total:
        return desired
    out = {}
    for url, _g in items:
        q = int(max(0, budget_chars) * desired[url] / total)
        out[url] = max(floor_chars, min(q, cap_chars))
    return out


def _part_url(part: dict) -> str:
    ref = part.get("image_url")
    if isinstance(ref, dict):
        return ref.get("url") or ""
    if isinstance(ref, str):
        return ref
    return part.get("url") or ""


def _compress_with_cache(raw: bytes, quota_chars: int, profile: str) -> tuple[str | None, dict]:
    """缓存优先的单图压缩；key=(sha256, profile, 配额桶)。"""
    digest = hashlib.sha256(raw).hexdigest()
    key = (digest, profile, quota_chars // _QUOTA_BUCKET)
    cached = _cache_lookup(key)
    tier = "memory"
    if cached is None:
        cached = _disk_lookup(key)
        if cached is not None:
            tier = "disk"
            _cache_store(key, *cached)
    if cached is not None:
        new_url, cached_info = cached
        return new_url, dict(cached_info, cache_hit=True, cache_tier=tier)
    new_url, info = _compress_one(raw, quota_chars, profile)
    if new_url:
        payload = {k: v for k, v in info.items()}
        _cache_store(key, new_url, payload)
        _disk_store(key, new_url, payload)
    return new_url, dict(info, cache_hit=False)


def shrink_images_in_messages(
    messages: list,
    body_bytes: int,
    *,
    trigger_bytes: int = TRIGGER_BYTES,
    target_bytes: int = TARGET_BYTES,
) -> tuple[list, dict | None]:
    """按「分辨率硬限 + 轮次分级」压缩 messages 中的 base64 图片（原地修改 part）。

    返回 (messages, report)；未触发/无图时 report 为 None。
    """
    slots = _image_slots(messages)
    if not slots:
        return messages, None
    groups = _group_images(messages, slots)

    over_side = any(
        g.get("dims") and max(g["dims"]) > MAX_IMAGE_SIDE for g in groups.values()
    )
    if body_bytes <= trigger_bytes and not over_side:
        return messages, None

    image_chars_before = sum(len(url) for _mi, _part, url in slots)
    non_image_bytes = max(0, body_bytes - image_chars_before)
    budget_chars = target_bytes - non_image_bytes
    report: dict = {
        "triggered": True,
        "body_bytes_before": body_bytes,
        "image_parts": len(slots),
        "unique_images": len(groups),
        "image_chars_before": image_chars_before,
        "non_image_bytes": non_image_bytes,
        "budget_chars": max(0, budget_chars),
    }
    if budget_chars <= 0:
        # 非图片部分已经占满目标；图片仍尽量压，报告标记便于排查。
        report["non_image_body_too_large"] = True

    classes: dict[str, list[tuple[str, dict]]] = {"hot": [], "warm": [], "history": []}
    for url, g in groups.items():
        classes[g["class"]].append((url, g))

    # 1) hot 优先：先满足新图质量；预算不足时只保底，不无限膨胀 body。
    hot_items = classes["hot"]
    hot_desired_total = sum(min(g["size"], _HOT_MAX_CHARS) for _url, g in hot_items)
    hot_min_total = len(hot_items) * _HOT_MIN_CHARS
    hot_budget = min(
        hot_desired_total,
        max(budget_chars, hot_min_total),
        _HOT_TOTAL_CAP_CHARS,
    )
    hot_quotas = _distribute_quotas(hot_items, hot_budget, _HOT_MAX_CHARS, _HOT_MIN_CHARS)
    hot_used = sum(hot_quotas.values())

    # 2) warm：上一轮，中等压缩。
    warm_items = classes["warm"]
    warm_desired_total = sum(min(g["size"], _WARM_MAX_CHARS) for _url, g in warm_items)
    warm_budget = min(warm_desired_total, max(0, budget_chars - hot_used))
    warm_quotas = _distribute_quotas(warm_items, warm_budget, _WARM_MAX_CHARS, _WARM_MIN_CHARS)
    warm_used = sum(warm_quotas.values())

    # 3) history：用剩余预算，预算为 0 时全部压到最低档。
    hist_items = classes["history"]
    hist_budget = max(0, budget_chars - hot_used - warm_used)
    hist_quotas = _distribute_quotas(hist_items, hist_budget, _HIST_MAX_CHARS, _HIST_MIN_CHARS)

    quotas = {**hot_quotas, **warm_quotas, **hist_quotas}

    details: list[dict] = []
    detail_by_url: dict[str, dict] = {}
    changed = 0
    for idx, (url, g) in enumerate(groups.items()):
        profile = g["class"]
        quota = quotas.get(url, _HIST_MIN_CHARS)
        dims = g.get("dims")
        over = bool(dims and max(dims) > MAX_IMAGE_SIDE)
        if len(url) <= quota and not over:
            info = {
                "index": idx, "occurrences": len(g["parts"]), "profile": profile,
                "class": profile, "quota_chars": quota, "skipped": "within_budget",
            }
            details.append(info)
            detail_by_url[url] = info
            continue
        try:
            raw = base64.b64decode(url.split(",", 1)[1])
        except Exception:
            info = {
                "index": idx, "occurrences": len(g["parts"]), "profile": profile,
                "class": profile, "quota_chars": quota, "skipped": "bad_base64",
            }
            details.append(info)
            detail_by_url[url] = info
            continue
        g["raw"] = raw
        new_url, info = _compress_with_cache(raw, quota, profile)
        info["class"] = profile
        info.update(index=idx, occurrences=len(g["parts"]), quota_chars=quota)
        if new_url and len(new_url) < len(url):
            for part in g["parts"]:
                _replace_url(part, new_url)
            info["changed"] = True
            changed += 1
        else:
            info["changed"] = False
        details.append(info)
        detail_by_url[url] = info

    def _after_estimate() -> int:
        return non_image_bytes + sum(
            len(u) for _mi, _part, u in _image_slots(messages)
        )

    after_estimate = _after_estimate()
    second_pass = False
    # 4) 二次兜底：仍超压缩通道上限时，只继续压 history（从大到小），不动 hot/warm。
    if after_estimate > OPENROUTER_COMPRESSED_BODY_LIMIT:
        hist_sorted = sorted(
            [(url, g) for url, g in classes["history"] if g.get("raw")],
            key=lambda item: len(_part_url(item[1]["parts"][0])),
            reverse=True,
        )
        for url, g in hist_sorted:
            if after_estimate <= OPENROUTER_COMPRESSED_BODY_LIMIT:
                break
            cur_url = _part_url(g["parts"][0])
            if len(cur_url) <= _HIST_MIN_CHARS:
                continue
            new_url, info = _compress_with_cache(g["raw"], _HIST_MIN_CHARS, "history")
            if not new_url or len(new_url) >= len(cur_url):
                continue
            for part in g["parts"]:
                _replace_url(part, new_url)
            prev = detail_by_url.get(url)
            if prev is not None:
                prev.update(info)
                prev["class"] = "history"
                prev["quota_chars"] = _HIST_MIN_CHARS
                prev["second_pass"] = True
                prev["changed"] = True
            second_pass = True
            after_estimate = _after_estimate()

    image_chars_after = sum(len(url) for _mi, _part, url in _image_slots(messages))
    report.update(
        hot_images=len(hot_items),
        warm_images=len(warm_items),
        history_images=len(hist_items),
        hot_quota_chars=hot_used,
        warm_quota_chars=warm_used,
        history_quota_chars=sum(hist_quotas.values()),
        image_chars_after=image_chars_after,
        body_bytes_after_estimate=after_estimate,
        compressed_images=changed,
        cache_hits=sum(1 for d in details if d.get("cache_hit")),
        exhausted_images=sum(1 for d in details if d.get("exhausted")),
        second_pass=second_pass,
        images=details,
    )
    if after_estimate > OPENROUTER_COMPRESSED_BODY_LIMIT:
        report["over_compressed_limit"] = True
        report["still_over_limit"] = True
    if after_estimate > OPENROUTER_RAW_BODY_LIMIT:
        report["over_raw_limit"] = True
    return messages, report
