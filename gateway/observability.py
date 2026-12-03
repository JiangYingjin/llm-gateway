"""请求观测（PROP-083 P5）：请求生命周期上下文 + 轻量指标。

- RequestContext：一次请求的统一事实源（request/route/attempt/终态），为未来「统一观测」收口
  现有散落日志（stream_log/write_chat_log_mongo）打底。
- RequestLifecycle：贯穿候选尝试、failover、事件消费和终态收口；各协议只补充事实，不再各自
  发明一套请求状态。
- record_metric()：按 (leaf_model, channel) 累计轻量指标（Redis hash），供容量规划/数据洞察。
  纯新增能力，不改动现有日志路径（行为零变化）。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Optional

from .events import Event, EventKind
from .redis import rd


@dataclass
class RequestContext:
    request_id: str = ""
    model: str = ""            # 请求模型名（叶子）
    leaf_model: str = ""       # 对外日志叶子模型名（resolve_leaf_model）
    channel: str = ""
    protocol: str = ""
    requested_protocol: str = ""  # 客户端请求协议
    leaf_protocol: str = ""       # 实际叶子上游协议
    conversion_mode: str = "native"  # native / compatibility / 具体转换名
    conversion_loss: list[str] = field(default_factory=list)
    session_id: str = ""
    user_id: str = ""
    ttft: Optional[float] = None
    elapsed: float = 0.0
    usage: dict = field(default_factory=dict)
    status: str = "ok"         # ok / error
    error: str = ""
    generation_id: str = ""
    route_model: str = ""       # 路由前的对外模型名
    route_reason: str = ""      # 叶子选择原因（affinity / score=0.83 / all-cooled-fallback）
    transport: str = ""         # http / sse / websocket 等
    client_surface: str = ""    # chat / responses / cpa 等入口
    usage_source: str = ""      # upstream / estimated / empty
    pricing_source: str = ""
    attempt: int = 0
    failover_count: int = 0
    error_class: str = ""
    termination: str = ""       # completed / error / aborted / client_cancelled
    attempt_history: list[dict] = field(default_factory=list)


class RequestLifecycle:
    """请求生命周期的唯一事实源。

    该对象只记录请求事实，不负责写 Mongo/MySQL/Redis。这样协议入口、执行器和日志后端可以
    渐进解耦：执行器记录 attempt/failover，协议消费事件，已有日志代码最终仍从同一个 context
    取值。``finish`` 可重复调用，便于流式取消和历史兜底日志路径安全收口。
    """

    _OUTPUT_KINDS = frozenset({
        EventKind.TEXT_DELTA,
        EventKind.REASONING_DELTA,
        EventKind.IMAGE_PART,
        EventKind.TOOL_CALL_START,
        EventKind.TOOL_CALL_DELTA,
        EventKind.TOOL_CALL_END,
    })

    def __init__(self, context: RequestContext | None = None):
        self.ctx = context or RequestContext()
        self._started_at = time.time()
        self._current_attempt: dict | None = None
        self._finalized = False

    def begin_attempt(self, config: dict | None = None, *, protocol: str = "",
                      transport: str = "") -> RequestContext:
        """记录一次真实上游尝试，并把当前路由事实同步到 context。"""
        config = config or {}
        self.ctx.attempt += 1
        self.ctx.leaf_model = (
            config.get("_leaf_model") or config.get("leaf_model")
            or config.get("model_name") or self.ctx.leaf_model
        )
        self.ctx.channel = str(config.get("channel") or self.ctx.channel or "")
        self.ctx.protocol = protocol or str(
            config.get("protocol") or config.get("provider") or self.ctx.protocol or ""
        )
        if self.ctx.protocol:
            self.ctx.leaf_protocol = self.ctx.protocol
        configured_mode = config.get("_conversion_mode") or config.get("conversion_mode")
        if configured_mode:
            self.ctx.conversion_mode = str(configured_mode)
        configured_loss = config.get("_conversion_loss") or config.get("conversion_loss")
        if configured_loss:
            values = configured_loss if isinstance(configured_loss, (list, tuple, set)) else [configured_loss]
            for item in values:
                if str(item) not in self.ctx.conversion_loss:
                    self.ctx.conversion_loss.append(str(item))
        if (
            self.ctx.requested_protocol
            and self.ctx.leaf_protocol
            and self.ctx.requested_protocol != self.ctx.leaf_protocol
            and self.ctx.conversion_mode == "native"
        ):
            self.ctx.conversion_mode = "compatibility"
        self.ctx.transport = transport or str(config.get("transport") or self.ctx.transport or "")
        if self.ctx.attempt > 1:
            # failover 原因已保留在上一条 attempt_history；顶层 error 表示当前 attempt。
            self.ctx.error = ""
            self.ctx.error_class = ""
        attempt = {
            "attempt": self.ctx.attempt,
            "leaf_model": self.ctx.leaf_model,
            "channel": self.ctx.channel,
            "protocol": self.ctx.protocol,
            "requested_protocol": self.ctx.requested_protocol,
            "leaf_protocol": self.ctx.leaf_protocol,
            "conversion_mode": self.ctx.conversion_mode,
            "conversion_loss": list(self.ctx.conversion_loss),
            "started_at": time.time(),
            "status": "running",
            "error": "",
        }
        self.ctx.attempt_history.append(attempt)
        self._current_attempt = attempt
        return self.ctx

    def observe_event(self, event: Event) -> RequestContext:
        """从统一事件流吸收 usage、TTFT、generation id 和错误事实。"""
        if event.usage:
            self.ctx.usage = event.usage
            self.ctx.usage_source = self.ctx.usage_source or "upstream"
        elif event.kind is EventKind.USAGE and isinstance(event.payload, dict):
            self.ctx.usage = event.payload
            self.ctx.usage_source = self.ctx.usage_source or "upstream"
        if (
            self.ctx.ttft is None
            and event.kind in self._OUTPUT_KINDS
            and event.payload
        ):
            self.ctx.ttft = round(max(0.0, time.time() - self._started_at), 3)
        if event.kind is EventKind.GENERATION_ID and event.payload:
            self.ctx.generation_id = str(event.payload)
        elif event.kind is EventKind.UPSTREAM_ERROR:
            self.ctx.error = str(event.payload or "上游请求失败")
            self.ctx.error_class = str(event.meta.get("error_class") or "upstream")
        elif event.kind is EventKind.DONE:
            self.ctx.termination = "completed"
        elif event.kind is EventKind.ABORTED:
            self.ctx.termination = "aborted"
        return self.ctx

    def failover(self, reason: str, next_config: dict | None = None, *, protocol: str = "") -> RequestContext:
        """关闭当前 attempt、增加 failover 计数并开始下一个 attempt。"""
        self.ctx.failover_count += 1
        self.ctx.error = reason
        self.ctx.error_class = self.ctx.error_class or "failover"
        self._close_attempt("failover", reason)
        return self.begin_attempt(next_config, protocol=protocol)

    def finish(self, *, status: str = "ok", error: str = "", termination: str | None = None,
               usage: dict | None = None, elapsed: float | None = None, ttft: float | None = None,
               generation_id: str = "") -> RequestContext:
        """收口请求；允许后续兜底路径补齐已知字段，但不反转已完成终态。"""
        if usage is not None:
            self.ctx.usage = usage
            self.ctx.usage_source = self.ctx.usage_source or "upstream"
        if ttft is not None:
            self.ctx.ttft = ttft
        if generation_id:
            self.ctx.generation_id = generation_id
        if elapsed is not None:
            self.ctx.elapsed = elapsed
        elif not self.ctx.elapsed:
            self.ctx.elapsed = round(max(0.0, time.time() - self._started_at), 3)
        if self._finalized:
            return self.ctx
        self.ctx.status = status
        if error:
            self.ctx.error = error
            self.ctx.error_class = self.ctx.error_class or "request"
        self.ctx.termination = termination or ("completed" if status == "ok" else "error")
        self._close_attempt(status, error)
        self._finalized = True
        return self.ctx

    def _close_attempt(self, status: str, error: str = "") -> None:
        if self._current_attempt is None:
            return
        self._current_attempt["status"] = status
        self._current_attempt["error"] = error
        self._current_attempt["ended_at"] = time.time()

    def snapshot_attempts(self) -> list[dict]:
        """返回 attempt 历史的独立副本，供异步日志线程安全持有。"""
        return copy.deepcopy(self.ctx.attempt_history)


def record_metric(ctx: RequestContext) -> None:
    """按 (leaf_model, channel) 累计轻量指标（Redis hash）。失败/异常静默（观测不阻塞业务）。"""
    if not ctx.leaf_model:
        return
    key = f"metrics:chat:{ctx.leaf_model}:{ctx.channel or 'default'}"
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
