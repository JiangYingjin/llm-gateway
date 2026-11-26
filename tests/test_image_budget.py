"""请求体图片体积治理（image_budget）回归测试。

覆盖：超限触发压缩、未超限零改动、非 data URL 跳过、重复图去重、
坏图/动图回退、alpha 图白底兜底、input_image 字符串形式。
"""

import base64
import io
import os

from PIL import Image

from gateway.image_budget import _compress_one, shrink_images_in_messages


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
    # 超过 MIN_IMAGE_BUDGET_CHARS 的坏数据，才会进入解码分支
    url = "data:image/png;base64," + "A" * (200 * 1024)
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
    """配额小到压无可压时：落到 512 兜底档并标记 exhausted。"""
    raw = _noise_png(600)

    url, info = _compress_one(raw, 1000)

    assert url is not None
    assert info["exhausted"] is True
    assert (info["to_width"], info["to_height"]) == (512, 512)
    assert _decode(url).size == (512, 512)


def test_text_only_body_too_large_is_reported():
    """非图片部分本身就超预算时不应继续压缩（压了也没用），只报告。"""
    url = _data_url(_noise_png(64))
    msgs = _messages(url)

    _, report = shrink_images_in_messages(
        msgs, 9 * 1024 * 1024, trigger_bytes=1_000_000, target_bytes=600_000
    )

    assert report["skipped"] == "non_image_body_too_large"
    assert msgs[0]["content"][1]["image_url"]["url"] == url
