"""协议注册表（PROP-083 P1/P2）：协议类注册 + provider 工厂，从 chat.py 抽出。

- PROTOCOL_CLASSES：协议名 → 协议类（原 chat.py 的 _PROVIDER_CLASSES）
- DEFAULT_PROTOCOL：兜底协议（模型配置无 upstreams 候选、又未显式写 provider 时）
- create_provider()：按协议构造 provider 实例（含 openai-chat 的 attribution、gemini 的 prompt 特判）

P2 协议统一 ctx 后，create_provider 的构造参数将收敛为 RequestContext。
"""

from __future__ import annotations

from typing import Any, Optional

from . import GeminiProtocol, OpenAIChatProtocol, OpenAIResponsesProtocol

PROTOCOL_CLASSES = {
    "openai-chat": OpenAIChatProtocol,              # PROP-070 协议名
    "openai-chat-completions": OpenAIChatProtocol,  # 旧 provider 名兼容
    "gemini": GeminiProtocol,
    "openai-responses": OpenAIResponsesProtocol,
}

# 兜底协议：模型配置既无 upstreams 候选、又未显式写 provider 时使用。
DEFAULT_PROTOCOL = "openai-chat-completions"


def create_provider(
    protocol: str,
    msgs: list,
    tools: list,
    tool_choice: str,
    prompt: str = "",
    attribution_headers: Optional[dict] = None,
) -> Any:
    """按协议构造 provider 实例（复刻 chat.py _create_provider 的全部特判）。"""
    cls = PROTOCOL_CLASSES.get(protocol)
    if not cls:
        raise ValueError(f"Invalid provider: {protocol}")
    if protocol == "openai-chat-completions":
        # 仅此精确名传 attribution（"openai-chat" 别名走默认构造，与旧行为一致）
        return cls(msgs, tools, tool_choice, attribution_headers=attribution_headers or {})
    if protocol == "gemini":
        return cls(msgs, tools, prompt)
    return cls(msgs, tools, tool_choice)
