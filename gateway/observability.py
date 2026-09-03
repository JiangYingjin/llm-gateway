"""请求观测（PROP-083 P5）：RequestContext + 轻量指标。

- RequestContext：一次请求的统一上下文（request_id/session/leaf_model/upstream/ttft/elapsed/
  usage/status/error），为未来「统一观测」收口现有散落日志（stream_log/write_chat_log_mongo）打底。
- record_metric()：按 (leaf_model, upstream_id) 累计轻量指标（Redis hash），供容量规划/数据洞察。
  纯新增能力，不改动现有日志路径（行为零变化）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .redis import rd


@dataclass
class RequestContext:
    request_id: str = ""
    model: str = ""            # 请求模型名（叶子）
    leaf_model: str = ""       # 对外日志叶子模型名（resolve_leaf_model）
    upstream_id: str = ""
    protocol: str = ""
    session_id: str = ""
    user_id: str = ""
    ttft: Optional[float] = None
    elapsed: float = 0.0
    usage: dict = field(default_factory=dict)
    status: str = "ok"         # ok / error
    error: str = ""
    generation_id: str = ""


def record_metric(ctx: RequestContext) -> None:
    """按 (leaf_model, upstream_id) 累计轻量指标（Redis hash）。失败/异常静默（观测不阻塞业务）。"""
    if not ctx.leaf_model:
        return
    key = f"metrics:chat:{ctx.leaf_model}:{ctx.upstream_id or 'default'}"
    try:
        u = ctx.usage or {}
        input_tokens = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        output_tokens = int(u.get("completion_tokens") or 0)
        pipe = rd.pipeline()
        pipe.hincrby(key, "requests", 1)
        if ctx.status != "ok":
            pipe.hincrby(key, "failures", 1)
        pipe.hincrbyfloat(key, "ttft_sum", ctx.ttft or 0.0)
        pipe.hincrbyfloat(key, "elapsed_sum", ctx.elapsed or 0.0)
        pipe.hincrby(key, "input_tokens", input_tokens)
        pipe.hincrby(key, "output_tokens", output_tokens)
        pipe.hset(key, "last_at", int(time.time()))
        pipe.execute()
    except Exception:
        pass
