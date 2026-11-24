"""本地词元估算：按模型族选择 tokenizer。

- DeepSeek 系（``ds/*``、``dsf``、``dsv4*``、``main`` 等）使用官方
  DeepSeek-V3 tokenizer（``assets/deepseek_v3_tokenizer.json``）。
- 其他模型使用 tiktoken ``o200k_base``。
- 图片按固定 258 tokens 折算（沿用 OpenAI 低分辨率口径）。

2026-11-25 实测（长中文样本）：DeepSeek 300 / o200k 440（+46.7%）/
cl100k 740（+146.7%）；英文样本三者一致；代码与 JSON 偏差约 ±10%。
JChat 主要面向 DeepSeek 模型且中文占比高，因此默认（未传 model）也走
DeepSeek tokenizer。
"""

import json
import logging
from functools import lru_cache
from pathlib import Path

import tiktoken

logger = logging.getLogger(__name__)

_ASSET_PATH = Path(__file__).parent / "assets" / "deepseek_v3_tokenizer.json"
_IMAGE_TOKENS = 258
_MESSAGE_OVERHEAD = 3
_DEEPSEEK_MARKERS = ("deepseek", "dsv4", "dsf", "ds/", "ds-", "/ds/")


def uses_deepseek_tokenizer(model: str) -> bool:
    """模型名是否属于 DeepSeek 系；空模型名按 JChat 主场景视为 DeepSeek。"""
    name = (model or "").strip().lower()
    if not name or name == "main":
        return True
    return any(marker in name for marker in _DEEPSEEK_MARKERS)


@lru_cache(maxsize=1)
def _o200k():
    return tiktoken.get_encoding("o200k_base")


@lru_cache(maxsize=1)
def _deepseek():
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(_ASSET_PATH))
    except Exception:
        logger.warning(
            "DeepSeek tokenizer unavailable, falling back to o200k: %s",
            _ASSET_PATH,
            exc_info=True,
        )
        return None


def count_text(text: str, model: str = "") -> int:
    if not text:
        return 0
    if uses_deepseek_tokenizer(model):
        tokenizer = _deepseek()
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(_o200k().encode(text))


def count_content(content, model: str = "") -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return count_text(content, model)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, str):
                total += count_text(part, model)
            elif isinstance(part, dict):
                part_type = part.get("type")
                if part_type in {"text", "input_text"}:
                    total += count_text(part.get("text") or "", model)
                elif part_type in {"image_url", "input_image", "image"}:
                    total += _IMAGE_TOKENS
                else:
                    total += count_text(
                        json.dumps(part, ensure_ascii=False), model
                    )
            else:
                total += count_text(str(part), model)
        return total
    return count_text(json.dumps(content, ensure_ascii=False), model)


def count_message(message, model: str = "") -> int:
    if not isinstance(message, dict):
        return count_text(str(message), model)
    total = _MESSAGE_OVERHEAD + count_content(message.get("content"), model)
    for key, value in message.items():
        if key == "content":
            continue
        total += count_text(f"{key}{json.dumps(value, ensure_ascii=False)}", model)
    return total


def estimate_messages_tokens(messages, model: str = "") -> int:
    return sum(count_message(message, model) for message in messages or [])
