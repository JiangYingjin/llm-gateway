"""上游抽象层：一个可独立寻址、可独立鉴权、可独立统计健康与成本的 LLM 端点。

对应提案 PROP-010（docs/proposals/PROP-010-upstream-registry.md）与
PROP-060（docs/proposals/PROP-060-dsv4f-unified-routing.md，策略路由字段）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Upstream:
    id: str                       # 全局唯一，如 "ark-jiangyj"、"ark-doubao"、"ark-feishu"、"ark-zdht"
    provider: str                 # 复用现有 provider 名："openai-chat-completions" | "openai-responses" | ...
    base_url: str
    api_key: str                  # 从 secrets 取值，不入库
    proxy: str = ""               # ""=直连；None 默认走 CLASH_PROXY_URL
    extra_body: Optional[dict] = None
    max_tokens: Optional[int] = None
    reasoning: Optional[dict] = None  # 上游默认思考行为（如 {"enabled": True}）；模型名显式配置优先，未配时采用
    # PROP-060 策略路由字段（可选，默认同优先级/全天/无配额限制）
    family: Optional[str] = None             # 等价组 id（如 "dsv4f"），同 family 可互为 failover
    cost_level: float = 0.5                  # 成本因子 0~1（越大越优先），基于真实每亿成本归一化
    time_windows: Optional[dict] = None      # 时段偏好 { "HH:MM-HH:MM": factor, "_default": factor }（本地时区）
    quota_threshold: float = 0.0             # 配额余量阈值（0~1，低于则降权）；0=不启用配额感知
