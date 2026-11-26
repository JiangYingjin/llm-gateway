"""请求体图片体积治理（image_budget）回归测试。

覆盖：超限触发压缩、未超限零改动、非 data URL 跳过、重复图去重、
坏图/动图回退、alpha 图白底兜底、input_image 字符串形式。
"""

import base64
import io
import os

import pytest
from PIL import Image

from gateway import image_budget
from gateway.image_budget import _compress_one, clear_result_cache, shrink_images_in_messages


@pytest.fixture(autouse=True)
def _isolated_disk_cache(tmp_path, monkeypatch):
    """测试不写系统缓存目录，且每个用例从空缓存开始。"""
    monkeypatch.setattr(image_budget, "_DISK_CACHE_DIR", str(tmp_path / "imgcache"))
    clear_result_cache()
    yield


def _noise_png(size: int = 700, mode: str = "RGB") -> bytes:
    """不可压缩的随机噪声图，用于模拟 agent 截图/照片。"""
    channels = 4 if mode == "RGBA" else 3
    raw = os.urandom(size * size * channels)
    img = Image.frombytes(mode, (size, size), raw)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def _messages(url: str, detail: str = "high") -> list:
    return [{"role": "user", "content": [
        {"type": "text", "text": "look at this"},
        {"type": "image_url", "image_url": {"url": url, "detail": detail}},
    ]}]


def _decode(url: str) -> Image.Image:
    raw = base64.b64decode(url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def test_shrinks_oversized_image_and_keeps_structure():
    url = _data_url(_noise_png())
    msgs = _messages(url)
    body_bytes = len(url) + 200  # 图片占请求体绝大部分

    _, report = shrink_images_in_messages(
        msgs, body_bytes, trigger_bytes=1_000_000, target_bytes=600_000
    )

    part = msgs[0]["content"][1]
    new_url = part["image_url"]["url"]
    assert report and report["triggered"] and report["compressed_images"] == 1
    assert len(new_url) < len(url)
    assert part["image_url"]["detail"] == "high"  # 保留其它字段
    assert new_url.startswith("data:image/")
    assert _decode(new_url).size[0] <= 2048
    assert report["body_bytes_after_estimate"] < body_bytes


def test_noop_when_under_trigger():
    url = _data_url(_noise_png(64))
    msgs = _messages(url)

    _, report = shrink_images_in_messages(msgs, 1024)

    assert report is None
    assert msgs[0]["content"][1]["image_url"]["url"] == url


def test_skips_non_data_url():
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]}]

    _, report = shrink_images_in_messages(msgs, 9 * 1024 * 1024)

    assert report is None
    assert msgs[0]["content"][0]["image_url"]["url"] == "https://example.com/a.png"


def test_dedup_repeated_image():
    url = _data_url(_noise_png())
    msgs = _messages(url)
    msgs.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
    ]})

    _, report = shrink_images_in_messages(
        msgs, 2 * len(url), trigger_bytes=1_000_000, target_bytes=800_000
    )

    assert report["image_parts"] == 2
    assert len(report["images"]) == 1
    assert report["images"][0]["occurrences"] == 2
    first = msgs[0]["content"][1]["image_url"]["url"]
    second = msgs[1]["content"][0]["image_url"]["url"]
    assert first == second and first != url


def test_bad_base64_falls_back():
    # 需要大于 hot 保底配额，才会进入解码分支
    url = "data:image/png;base64," + "A" * (800 * 1024)
    msgs = _messages(url)

    _, report = shrink_images_in_messages(
        msgs, len(url) + 100, trigger_bytes=1, target_bytes=150_000
    )

    assert report and report["compressed_images"] == 0
    assert report["images"][0]["skipped"].startswith("error:")
    assert msgs[0]["content"][1]["image_url"]["url"] == url


def test_alpha_png_stays_decodable():
    url = _data_url(_noise_png(500, "RGBA"))
    msgs = _messages(url)

    _, report = shrink_images_in_messages(
        msgs, len(url) + 100, trigger_bytes=500_000, target_bytes=400_000
    )

    new_url = msgs[0]["content"][1]["image_url"]["url"]
    img = _decode(new_url)
    assert report["compressed_images"] == 1
    assert img.size[0] <= 2048


def test_input_image_string_form():
    url = _data_url(_noise_png())
    msgs = [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]

    _, report = shrink_images_in_messages(
        msgs, len(url) + 100, trigger_bytes=1_000_000, target_bytes=600_000
    )

    new_url = msgs[0]["content"][0]["image_url"]
    assert report["compressed_images"] == 1
    assert len(new_url) < len(url)


def test_compress_one_exhausted_at_lowest_candidate():
    """配额小到压无可压时：落到 256 兜底档并标记 exhausted。"""
    raw = _noise_png(600)

    url, info = _compress_one(raw, 1000)

    assert url is not None
    assert info["exhausted"] is True
    assert (info["to_width"], info["to_height"]) == (256, 256)
    assert _decode(url).size == (256, 256)


def test_result_cache_reuses_compression():
    """重试同一张图（同一 body）时直接复用上次压缩结果。"""
    url = _data_url(_noise_png())
    body = len(url) + 100

    msgs1 = _messages(url)
    _, r1 = shrink_images_in_messages(
        msgs1, body, trigger_bytes=1_000_000, target_bytes=600_000
    )
    assert r1["cache_hits"] == 0

    msgs2 = _messages(url)  # 模拟客户端重试：原图内容不变
    _, r2 = shrink_images_in_messages(
        msgs2, body, trigger_bytes=1_000_000, target_bytes=600_000
    )

    assert r2["cache_hits"] == 1
    assert r2["images"][0]["cache_hit"] is True
    assert r2["images"][0]["cache_tier"] == "memory"
    assert msgs2[0]["content"][1]["image_url"]["url"] == msgs1[0]["content"][1]["image_url"]["url"]


def test_disk_cache_survives_memory_clear():
    """进程重启（内存清空）后仍能命中磁盘缓存。"""
    url = _data_url(_noise_png())
    body = len(url) + 100

    msgs1 = _messages(url)
    shrink_images_in_messages(msgs1, body, trigger_bytes=1_000_000, target_bytes=600_000)
    clear_result_cache()  # 模拟重启：只清内存

    msgs2 = _messages(url)
    _, r2 = shrink_images_in_messages(
        msgs2, body, trigger_bytes=1_000_000, target_bytes=600_000
    )

    assert r2["cache_hits"] == 1
    assert r2["images"][0]["cache_tier"] == "disk"
    assert msgs2[0]["content"][1]["image_url"]["url"] == msgs1[0]["content"][1]["image_url"]["url"]


def test_text_only_body_too_large_is_reported():
    """非图片部分本身就超预算时：标记 non_image_body_too_large，小图原样保留。"""
    url = _data_url(_noise_png(64))
    msgs = _messages(url)

    _, report = shrink_images_in_messages(
        msgs, 9 * 1024 * 1024, trigger_bytes=1_000_000, target_bytes=600_000
    )

    assert report["non_image_body_too_large"] is True
    assert report["compressed_images"] == 0
    assert msgs[0]["content"][1]["image_url"]["url"] == url


def _jpeg(width: int, height: int, quality: int = 35) -> bytes:
    raw = os.urandom(width * height * 3)
    img = Image.frombytes("RGB", (width, height), raw)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def test_over_side_image_downscaled_even_when_body_small():
    """4K 类图片即使 body 未超触发阈值，也必须降到长边 2048。"""
    url = _data_url(_jpeg(3200, 1800), "image/jpeg")
    msgs = _messages(url)
    body = len(url) + 200
    # 确认这张图本身没有触发预算阈值（只由分辨率硬限触发）
    assert body < image_budget.TRIGGER_BYTES

    _, report = shrink_images_in_messages(msgs, body)

    assert report and report["compressed_images"] == 1
    new_url = msgs[0]["content"][1]["image_url"]["url"]
    assert max(_decode(new_url).size) <= image_budget.MAX_IMAGE_SIDE


def test_hot_keeps_higher_resolution_than_history():
    """同一请求里：当前轮新图保分辨率，历史图被激进压缩。"""
    hot_url = _data_url(_noise_png(1600))
    warm_url = _data_url(_noise_png(1600))
    hist_url = _data_url(_noise_png(1600))
    msgs = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": hist_url}},
        ]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": warm_url}},
        ]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": hot_url}},
        ]},
    ]
    body = len(hot_url) + len(warm_url) + len(hist_url)

    _, report = shrink_images_in_messages(
        msgs, body, trigger_bytes=1, target_bytes=1_500_000
    )

    assert report["hot_images"] == 1
    assert report["warm_images"] == 1
    assert report["history_images"] == 1
    by_class = {d["class"]: d for d in report["images"]}
    assert by_class["hot"]["to_width"] > by_class["history"]["to_width"]
    assert by_class["history"]["to_width"] <= 512


def test_duplicate_image_appearing_in_current_turn_is_hot():
    """同一张图在历史与当前轮重复出现：按最新位置算 hot，且只压一次。"""
    url = _data_url(_noise_png(1200))
    msgs = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
        ]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]

    _, report = shrink_images_in_messages(
        msgs, 2 * len(url), trigger_bytes=1, target_bytes=1_000_000
    )

    assert report["unique_images"] == 1
    assert report["images"][0]["class"] == "hot"
    assert report["images"][0]["occurrences"] == 2
    assert msgs[0]["content"][0]["image_url"]["url"] == msgs[2]["content"][0]["image_url"]["url"]


def test_non_image_over_compressed_limit_flags():
    """非图片部分让 body 超过压缩通道上限时，报告 over_compressed_limit。"""
    url = _data_url(_noise_png(64))
    msgs = _messages(url)
    body = 9 * 1024 * 1024

    _, report = shrink_images_in_messages(
        msgs, body, trigger_bytes=1_000_000, target_bytes=5 * 1024 * 1024
    )

    assert report["over_compressed_limit"] is True
    assert report.get("over_raw_limit") is not True
