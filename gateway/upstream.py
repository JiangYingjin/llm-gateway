"""上游抽象层：一个可独立寻址、可独立鉴权、可独立统计健康与成本的 LLM 端点。

对应提案 PROP-010（docs/proposals/PROP-010-upstream-registry.md）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Upstream:
    id: str                       # 全局唯一，如 "ark-coding-plan"、"ark-agent-plan"
    provider: str                 # 复用现有 provider 名："openai-chat-completions" | "openai-responses" | ...
    base_url: str
    api_key: str                  # 从 secrets 取值，不入库
    proxy: str = ""               # ""=直连；None 默认走 CLASH_PROXY_URL
    extra_body: Optional[dict] = None
    max_tokens: Optional[int] = None
    # 未来扩展（PROP-050）：region、priority、family（等价组）、quota、cost_fn 等
