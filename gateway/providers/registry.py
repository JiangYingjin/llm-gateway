"""协议注册表（PROP-083 P1/P2）：协议类注册 + provider 工厂，从 chat.py 抽出。

- PROTOCOL_CLASSES：协议名 → 协议类（原 chat.py 的 _PROVIDER_CLASSES）
- DEFAULT_PROTOCOL：兜底协议（模型配置无 candidates 候选、又未显式写 provider 时）
- create_provider()：按协议构造 provider（统一接收 ProtocolContext，消除构造特判）
"""

from __future__ import annotations

from typing import Any

from . import GeminiProtocol, OpenAIChatProtocol, OpenAIResponsesProtocol
from .context import ProtocolContext
from .gemini_internal import GeminiInternalProtocol
from .openai_images import OpenAIImagesProtocol

PROTOCOL_CLASSES = {
    "openai-chat": OpenAIChatProtocol,              # PROP-070 协议名
    "openai-chat-completions": OpenAIChatProtocol,  # 旧 provider 名兼容
    "gemini": GeminiProtocol,
    "gemini-internal": GeminiInternalProtocol,      # Google Cloud Code v1internal（Antigravity 直连）
    "openai-responses": OpenAIResponsesProtocol,
    # Images API（Codex 原生图像直连契约）：非流式单次调用，由 execute_call 驱动
    "openai-images": OpenAIImagesProtocol,
}

# 兜底协议：模型配置既无 candidates 候选、又未显式写 provider 时使用。
DEFAULT_PROTOCOL = "openai-chat-completions"


def create_provider(protocol: str, ctx: ProtocolContext) -> Any:
    """按协议构造 provider 实例（P2c 起统一接收 ProtocolContext，协议统一 __init__(ctx)）。"""
    cls = PROTOCOL_CLASSES.get(protocol)
    if not cls:
        raise ValueError(f"Invalid provider: {protocol}")
    return cls(ctx)
