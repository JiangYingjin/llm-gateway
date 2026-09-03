"""ProtocolContext（PROP-083 P2c）：统一三个协议类的构造参数。

把散落的 messages/tools/tool_choice/prompt/attribution_headers（以及预留的 session）
收敛为单一 context 对象，消除 registry.create_provider 的 if/else 特判与协议构造签名差异。
新增协议只需实现 __init__(ctx) + stream(config) -> 事件流。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProtocolContext:
    messages: list
    tools: list
    tool_choice: str = "auto"
    prompt: str = ""
    attribution_headers: Optional[dict] = None
    session: Optional[str] = None  # 预留：WS 增量续聊 / session 亲和（PROP-020/082）
