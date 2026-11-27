"""请求执行器（PROP-083 P4 / PROP-090）：按解析计划执行 + 错误分域。

`resolve()` 已经给出有序端点 cfg 列表；执行器只按序尝试、按作用域冷却，不再重排或打分。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
import asyncio
import logging
import re
from typing import Any, Optional

from .modelcfg import endpoints_of_channel
from .events import Event, EventKind
from .failover import notify_failover
from .upstream_health import mark_endpoint_failure as up_mark_failure
from .upstream_health import mark_endpoint_success as up_mark_success
from .observability import RequestLifecycle


logger = logging.getLogger(__name__)


_STATUS_PATTERNS = (
    re.compile(r"\bHTTP\s+(\d{3})\b", re.IGNORECASE),
    re.compile(r"\((\d{3})\)"),
    re.compile(r"\bstatus(?:_code)?\s*[=:]?\s*(\d{3})\b", re.IGNORECASE),
)

# 请求本身有问题的状态码：换候选/冷却上游都无意义，应直接回给客户端。
CLIENT_ERROR_STATUSES = frozenset({400, 404, 409, 413, 422})

# 429/quota 且路由里没有其它候选时，对同一候选做短退避重试。
# 典型场景：Antigravity Neon 等 premium 档偶发上游容量拒绝（RESOURCE_EXHAUSTED），
# 单叶子路由没有可切换端点，原地重试一次通常即可恢复。
SAME_LEAF_QUOTA_RETRIES = 2
SAME_LEAF_QUOTA_BACKOFF = (0.5, 1.0)


def next_failover(base_cfg: dict, tried: set, affinity_key=None,
                  require_input: Optional[str] = None) -> Optional[tuple]:
    """兼容旧签名的入口；实际按解析计划取下一个端点。"""
    return next_from_plan(base_cfg, tried)


def next_from_plan(base_cfg: dict, tried: set) -> Optional[tuple]:
    """从解析计划里取下一个未尝试的端点 cfg。"""
    plan = base_cfg.get("_plan") or []
    while plan:
        cfg = plan.pop(0)
        leaf = cfg.get("_leaf_model") or ""
        if leaf in tried:
            continue
        return cfg, cfg.get("protocol") or cfg.get("provider")
    return None


def _mark_failure(cfg: dict, message: str) -> None:
    """按错误作用域冷却：401/403 冷整条通道，其余只冷当前端点。"""
    leaf = cfg.get("_leaf_model") or ""
    if not leaf:
        return
    if _status_from_error(message) in (401, 403):
        for ep in endpoints_of_channel(cfg.get("channel") or ""):
            up_mark_failure(ep, message)
    else:
        up_mark_failure(leaf, message)


def _mark_success(cfg: dict) -> None:
    leaf = cfg.get("_leaf_model") or ""
    if leaf:
        up_mark_success(leaf)


def classify_upstream_error(
    message: str, status: Optional[int] = None, *, channel: str = "",
) -> str:
    """分类上游错误，决定是否冷却并尝试路由中的下一个端点。

    OpenRouter 的 404 ``No endpoints found`` 表示聚合器没有可用履约端点，
    与请求级 404 不同，应允许切换到其他叶子。其它 400/404/409/413/422
    仍按请求错误处理，不冷却、不 failover。
    """
    if status is None:
        status = _status_from_error(message)
    m = (message or "").lower()
    if status == 429 or any(k in m for k in ("rate_limit", "usage_limit", "quota", "insufficient_quota")):
        return "quota"
    if (
        status == 404
        and channel == "openrouter"
        # 只匹配「模型无可用端点」这一种：图像模态类的
        # "No endpoints found that support image input" 仍按请求错误处理。
        and re.search(r'"message"\s*:\s*"No endpoints found for\s', message or "", re.IGNORECASE)
    ):
        return "retryable"
    if status in CLIENT_ERROR_STATUSES:
        return "client"
    if status is not None and 500 <= status < 600:
        return "retryable"
    return "permanent"


def _status_from_error(message: str) -> int | None:
    for pattern in _STATUS_PATTERNS:
        match = pattern.search(message or "")
        if match:
            return int(match.group(1))
    return None


_INTERNAL_CAPABILITY_ATTRS = ("raw_stream", "raw_call", "generate")


def is_internal_capability_error(err: Exception | str) -> bool:
    """判断错误是否来自网关内部能力缺口，而不是上游故障。

    典型场景：Responses 原生执行面用 ``provider.raw_stream`` / ``raw_call`` 驱动叶子，
    而 chat / gemini 协议叶子只有 ``generate()``；一旦协议不匹配就抛 ``AttributeError``。
    这类错误与叶子健康无关：既不能给它写冷却（否则健康的 chat 叶子被误判为故障），
    也不能发「叶子故障自动切换」通知（会误导运维）。切换候选本身仍然是合理的，
    所以只降级为 internal 原因并记录诊断。

    正常路径已由 ``providers/responses_facade`` 收敛（协议不匹配时自动合成 Responses
    能力），这里是防止未来再出现同类能力缺口的兜底。
    """
    if isinstance(err, Exception):
        if err.__class__.__name__ == "ResponsesFacadeError":
            return True
        text = str(err) or err.__class__.__name__
    else:
        text = str(err or "")
    if "ResponsesFacadeError" in text or "无法驱动" in text:
        return True
    if "object has no attribute" not in text:
        return False
    return any(attr in text for attr in _INTERNAL_CAPABILITY_ATTRS)


def _has_emitted_output(event: Event) -> bool:
    """判断事件是否已经使请求不可安全重放。"""
    if event.kind in {
        EventKind.TEXT_DELTA,
        EventKind.REASONING_DELTA,
        EventKind.IMAGE_PART,
        EventKind.TOOL_CALL_START,
        EventKind.TOOL_CALL_DELTA,
        EventKind.TOOL_CALL_END,
    }:
        return bool(event.payload)
    return False


class RequestExecutor:
    """请求候选序列执行器。next() 返回 (provider, cfg, provider_name) 或 None（无候选）。

    - 首次：返回路由层已 resolve 的候选（first_provider/first_cfg，不重建）
    - 后续：next_failover 按得分序返回未尝试且健康的候选（create_provider 重建 + provider_name）
    - tried 在内部维护（与消费端共享同一序列的尝试记录）
    """

    def __init__(
        self,
        first_provider: object,
        first_cfg: dict,
        base_cfg: dict,
        create_provider: Callable[[str, dict], object],
        affinity_key: Optional[Callable] = None,   # 兼容旧调用方；PROP-090 已删除亲和
        tried: Optional[set] = None,
        require_input: Optional[str] = None,       # 兼容旧调用方；过滤已在 resolve 完成
        lifecycle: RequestLifecycle | None = None,
    ):
        self.lifecycle = lifecycle
        self._pending_first = (first_provider, first_cfg)
        self.base_cfg = base_cfg
        self.create_provider = create_provider
        self.tried = tried if tried is not None else set()
        self.current_provider: object | None = None
        self.current_config: dict = {}
        self.current_provider_name: str = ""
        self.failover_count = 0

    def next(self) -> Optional[tuple]:
        """下一个候选 (provider, cfg, provider_name)；无候选返回 None。"""
        if self._pending_first is not None:
            prov, cfg = self._pending_first
            self._pending_first = None
            pn = None
        else:
            nxt = next_failover(self.base_cfg, self.tried, None)
            if nxt is None:
                return None
            cfg, pn = nxt
            prov = self.create_provider(pn, cfg)
        leaf = cfg.get("_leaf_model") or ""
        if leaf:
            self.tried.add(leaf)
        self.current_provider = prov
        self.current_config = cfg
        self.current_provider_name = pn or cfg.get("protocol") or cfg.get("provider") or ""
        return prov, cfg, pn

    async def execute(
        self,
        generate: Callable[[object, dict], AsyncIterator[Event]],
        *,
        model: str = "",
        on_failover: Callable[[dict, dict, str], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[Event]:
        """执行候选并按事件语义决定是否 failover。

        这里是唯一的尝试状态机：只有「尚未输出 + before_emit + 可重试错误」
        才会切换候选；参数类 4xx、已输出后的错误和客户端取消不会重放。
        兼容消费端仍可把最终 ``UPSTREAM_ERROR`` 当作普通错误事件处理。
        """
        candidate = self.next()
        if candidate is None:
            if self.lifecycle:
                self.lifecycle.finish(status="error", error="无可用候选上游")
            yield Event(EventKind.UPSTREAM_ERROR, "无可用候选上游", None, {"phase": "before_emit"})
            return

        attempt_started = False
        same_leaf_retries = 0
        while candidate is not None:
            provider, config, _ = candidate
            emitted = False
            switched = False
            leaf = config.get("_leaf_model") or config.get("model_name") or ""
            if self.lifecycle and not attempt_started:
                self.lifecycle.begin_attempt(
                    config,
                    protocol=self.current_provider_name,
                    transport=str(config.get("transport") or ""),
                )
                attempt_started = True
            try:
                async for event in generate(provider, config):
                    if self.lifecycle:
                        self.lifecycle.observe_event(event)
                    if _has_emitted_output(event):
                        emitted = True
                    if event.kind is not EventKind.UPSTREAM_ERROR:
                        yield event
                        continue

                    message = str(event.payload or "上游请求失败")
                    phase = event.meta.get("phase", "before_emit")
                    classification = classify_upstream_error(
                        message, _status_from_error(message),
                        channel=config.get("channel") or "",
                    )
                    if classification == "client":
                        # 请求本身有错（体积/上下文/参数）：不冷却上游、不换候选；
                        # 直接交给上层映射成 4xx。
                        if self.lifecycle:
                            self.lifecycle.finish(
                                status="error", error=message, termination="error",
                            )
                        yield event
                        return
                    can_switch = (
                        not emitted
                        and phase != "after_emit"
                        and classification in {"quota", "retryable"}
                    )
                    failure_marked = False
                    if can_switch:
                        next_candidate = self.next()
                        if next_candidate is not None:
                            _mark_failure(config, message)
                            failure_marked = True
                            next_config = next_candidate[1]
                            self.failover_count += 1
                            reason = f"{classification}: {message}"
                            logger.warning(
                                "请求 failover: %s 失败(%s) → %s",
                                leaf, message[:500], next_config.get("_leaf_model"),
                            )
                            if on_failover is not None:
                                result = on_failover(config, next_config, reason)
                                if result is not None:
                                    await result
                            if self.lifecycle:
                                self.lifecycle.failover(
                                    reason,
                                    next_config,
                                    protocol=self.current_provider_name,
                                )
                                attempt_started = True
                            notify_failover(
                                model, leaf, next_config.get("_leaf_model", ""), reason,
                            )
                            same_leaf_retries = 0
                            candidate = next_candidate
                            switched = True
                            break
                        if (
                            classification == "quota"
                            and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES
                        ):
                            delay = SAME_LEAF_QUOTA_BACKOFF[
                                min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)
                            ]
                            same_leaf_retries += 1
                            logger.warning(
                                "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                                same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                            )
                            if self.lifecycle:
                                self.lifecycle.failover(
                                    f"quota_retry {same_leaf_retries}/{SAME_LEAF_QUOTA_RETRIES}: {message}",
                                    config,
                                    protocol=self.current_provider_name,
                                )
                                attempt_started = True
                            await asyncio.sleep(delay)
                            switched = True
                            break
                        _mark_failure(config, message)
                        failure_marked = True
                    if not failure_marked:
                        _mark_failure(config, message)
                    if self.lifecycle:
                        self.lifecycle.finish(status="error", error=message, termination="error")
                    yield event
                    return
            except Exception as exc:  # noqa: BLE001
                message = str(exc) or exc.__class__.__name__
                status = getattr(exc, "status_code", None) or _status_from_error(message)
                classification = classify_upstream_error(
                    message, status, channel=config.get("channel") or "",
                )
                if classification == "client" and not emitted:
                    # 本地预检（如 >30MiB）或请求级 4xx：不冷却、不换候选。
                    if self.lifecycle:
                        self.lifecycle.finish(
                            status="error", error=message, termination="error",
                        )
                    yield Event(
                        EventKind.UPSTREAM_ERROR, message, None, {"phase": "before_emit"}
                    )
                    return
                if not emitted:
                    # 异常（连接重置/超时/鉴权等）默认按可重试处理：冷却当前端点并尝试下一候选。
                    # 只有明确的请求级 4xx（classification == "client"）才在上方直接返回。
                    next_candidate = self.next()
                    if next_candidate is not None:
                        _mark_failure(config, message)
                        next_config = next_candidate[1]
                        self.failover_count += 1
                        reason = f"{'quota' if classification == 'quota' else 'retryable'}: {message}"
                        if on_failover is not None:
                            result = on_failover(config, next_config, reason)
                            if result is not None:
                                await result
                        if self.lifecycle:
                            self.lifecycle.failover(
                                reason,
                                next_config,
                                protocol=self.current_provider_name,
                            )
                            attempt_started = True
                        notify_failover(
                            model, leaf, next_config.get("_leaf_model", ""), reason,
                        )
                        same_leaf_retries = 0
                        candidate = next_candidate
                        continue
                    if (
                        classification == "quota"
                        and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES
                    ):
                        delay = SAME_LEAF_QUOTA_BACKOFF[
                            min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)
                        ]
                        same_leaf_retries += 1
                        logger.warning(
                            "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                            same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    _mark_failure(config, message)
                if self.lifecycle:
                    self.lifecycle.finish(
                        status="error", error=message,
                        termination="error",
                    )
                yield Event(EventKind.UPSTREAM_ERROR, message, None, {"phase": "after_emit" if emitted else "before_emit"})
                return

            if switched:
                continue
            _mark_success(config)
            if self.lifecycle:
                self.lifecycle.finish(status="ok", termination="completed")
            return

    async def execute_call(
        self,
        call: Callable[[object, dict], Awaitable[Any]],
        *,
        model: str = "",
        error_from_result: Callable[[Any], str | None] | None = None,
        on_failover: Callable[[dict, dict, str], Awaitable[None] | None] | None = None,
    ) -> Any:
        """执行一个尚未向客户端输出的完整调用。

        原生 Responses ``raw_call`` 会先完整读取上游响应，再把响应交给适配器。这个阶段可以
        安全复用统一候选执行策略：429/5xx 或调用异常发生时切换候选；4xx 参数错误和最后一
        个候选的失败结果则原样交给调用方。流式生成器仍使用 ``execute``，避免中途输出重放。
        """
        candidate = self.next()
        if candidate is None:
            if self.lifecycle:
                self.lifecycle.finish(status="error", error="无可用候选上游")
            raise RuntimeError("无可用候选上游")

        attempt_started = False
        same_leaf_retries = 0
        while candidate is not None:
            provider, config, _ = candidate
            leaf = config.get("_leaf_model") or config.get("model_name") or ""
            if self.lifecycle and not attempt_started:
                self.lifecycle.begin_attempt(
                    config,
                    protocol=self.current_provider_name,
                    transport=str(config.get("transport") or "http"),
                )
                attempt_started = True
            try:
                result = await call(provider, config)
            except Exception as exc:  # noqa: BLE001
                message = str(exc) or exc.__class__.__name__
                status = getattr(exc, "status_code", None) or _status_from_error(message)
                classification = classify_upstream_error(
                    message, status, channel=config.get("channel") or "",
                )
                if classification == "client":
                    # 请求级 4xx：不冷却、不换候选，原样交给调用方。
                    raise
                internal = is_internal_capability_error(exc)
                if internal:
                    logger.warning("网关内部能力缺口（不记上游故障、不通知叶子故障）: %s", message[:500])
                next_candidate = self.next()
                if next_candidate is not None:
                    if not internal:
                        _mark_failure(config, message)
                    next_config = next_candidate[1]
                    self.failover_count += 1
                    reason = (
                        f"{'internal' if internal else ('quota' if classification == 'quota' else 'retryable')}: {message}"
                    )
                    if on_failover is not None:
                        callback_result = on_failover(config, next_config, reason)
                        if callback_result is not None:
                            await callback_result
                    if self.lifecycle:
                        self.lifecycle.failover(
                            reason, next_config, protocol=self.current_provider_name,
                        )
                        attempt_started = True
                    if not internal:
                        notify_failover(
                            model, leaf, next_config.get("_leaf_model", ""), reason,
                        )
                    same_leaf_retries = 0
                    candidate = next_candidate
                    continue
                if classification == "quota" and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES:
                    delay = SAME_LEAF_QUOTA_BACKOFF[min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)]
                    same_leaf_retries += 1
                    logger.warning(
                        "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                        same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                if not internal:
                    _mark_failure(config, message)
                if self.lifecycle:
                    self.lifecycle.finish(status="error", error=message, termination="error")
                raise

            message = error_from_result(result) if error_from_result is not None else None
            if message:
                classification = classify_upstream_error(
                    message, channel=config.get("channel") or "",
                )
                next_candidate = self.next() if classification in {"quota", "retryable"} else None
                if next_candidate is not None:
                    _mark_failure(config, message)
                    next_config = next_candidate[1]
                    self.failover_count += 1
                    reason = f"{classification}: {message}"
                    logger.warning(
                        "请求 failover: %s 失败(%s) → %s",
                        leaf, message[:500], next_config.get("_leaf_model"),
                    )
                    if on_failover is not None:
                        callback_result = on_failover(config, next_config, reason)
                        if callback_result is not None:
                            await callback_result
                    if self.lifecycle:
                        self.lifecycle.failover(
                            reason, next_config, protocol=self.current_provider_name,
                        )
                        attempt_started = True
                    notify_failover(
                        model, leaf, next_config.get("_leaf_model", ""), reason,
                    )
                    same_leaf_retries = 0
                    candidate = next_candidate
                    continue
                if classification == "quota" and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES:
                    delay = SAME_LEAF_QUOTA_BACKOFF[min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)]
                    same_leaf_retries += 1
                    logger.warning(
                        "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                        same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                _mark_failure(config, message)
                if self.lifecycle:
                    self.lifecycle.finish(status="error", error=message, termination="error")
                return result

            _mark_success(config)
            if self.lifecycle:
                self.lifecycle.finish(status="ok", termination="completed")
            return result

    async def execute_raw_stream(
        self,
        stream: Callable[[object, dict], AsyncIterator[Any]],
        *,
        model: str = "",
        error_from_chunk: Callable[[Any], str | None] | None = None,
        has_output: Callable[[Any], bool] | None = None,
        on_failover: Callable[[dict, dict, str], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[Any]:
        """执行原始协议流，并在有效输出前统一处理可重试错误。

        该模式保留原始 chunk 给协议适配器，不强迫 Responses/未来协议先降级为内部 Event。
        ``has_output`` 由协议定义“已经不可安全重放”的语义；一旦为真，后续异常只向上抛出，
        不会重新请求第二个候选。
        """
        candidate = self.next()
        if candidate is None:
            if self.lifecycle:
                self.lifecycle.finish(status="error", error="无可用候选上游")
            raise RuntimeError("无可用候选上游")

        attempt_started = False
        same_leaf_retries = 0
        while candidate is not None:
            provider, config, _ = candidate
            emitted = False
            switched = False
            leaf = config.get("_leaf_model") or config.get("model_name") or ""
            if self.lifecycle and not attempt_started:
                self.lifecycle.begin_attempt(
                    config,
                    protocol=self.current_provider_name,
                    transport=str(config.get("transport") or "sse"),
                )
                attempt_started = True
            try:
                async for chunk in stream(provider, config):
                    if has_output is not None and has_output(chunk):
                        emitted = True
                    message = error_from_chunk(chunk) if error_from_chunk is not None else None
                    if message:
                        classification = classify_upstream_error(
                            message, channel=config.get("channel") or "",
                        )
                        can_switch = not emitted and classification in {"quota", "retryable"}
                        if can_switch:
                            next_candidate = self.next()
                            if next_candidate is not None:
                                _mark_failure(config, message)
                                next_config = next_candidate[1]
                                self.failover_count += 1
                                reason = f"{classification}: {message}"
                                if on_failover is not None:
                                    callback_result = on_failover(config, next_config, reason)
                                    if callback_result is not None:
                                        await callback_result
                                if self.lifecycle:
                                    self.lifecycle.failover(
                                        reason, next_config, protocol=self.current_provider_name,
                                    )
                                    attempt_started = True
                                notify_failover(
                                    model, leaf, next_config.get("_leaf_model", ""), reason,
                                )
                                same_leaf_retries = 0
                                candidate = next_candidate
                                switched = True
                                break
                            if classification == "quota" and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES:
                                delay = SAME_LEAF_QUOTA_BACKOFF[min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)]
                                same_leaf_retries += 1
                                logger.warning(
                                    "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                                    same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                                )
                                await asyncio.sleep(delay)
                                switched = True
                                break
                            _mark_failure(config, message)
                        if not can_switch:
                            _mark_failure(config, message)
                        if self.lifecycle:
                            self.lifecycle.finish(
                                status="error", error=message, termination="error",
                            )
                        yield chunk
                        return
                    yield chunk
            except Exception as exc:  # noqa: BLE001
                message = str(exc) or exc.__class__.__name__
                status = getattr(exc, "status_code", None) or _status_from_error(message)
                classification = classify_upstream_error(
                    message, status, channel=config.get("channel") or "",
                )
                if classification == "client" and not emitted:
                    if self.lifecycle:
                        self.lifecycle.finish(
                            status="error", error=message, termination="error",
                        )
                    yield Event(
                        EventKind.UPSTREAM_ERROR, message, None, {"phase": "before_emit"}
                    )
                    return
                if not emitted:
                    internal = is_internal_capability_error(exc)
                    if internal:
                        logger.warning(
                            "网关内部能力缺口（不记上游故障、不通知叶子故障）: %s",
                            message[:500],
                        )
                    next_candidate = self.next()
                    if next_candidate is not None:
                        if not internal:
                            _mark_failure(config, message)
                        next_config = next_candidate[1]
                        self.failover_count += 1
                        reason = (
                            f"{'internal' if internal else ('quota' if classification == 'quota' else 'retryable')}: {message}"
                        )
                        if on_failover is not None:
                            callback_result = on_failover(config, next_config, reason)
                            if callback_result is not None:
                                await callback_result
                        if self.lifecycle:
                            self.lifecycle.failover(
                                reason, next_config, protocol=self.current_provider_name,
                            )
                            attempt_started = True
                        if not internal:
                            notify_failover(
                                model, leaf, next_config.get("_leaf_model", ""), reason,
                            )
                        same_leaf_retries = 0
                        candidate = next_candidate
                        continue
                    if classification == "quota" and same_leaf_retries < SAME_LEAF_QUOTA_RETRIES:
                        delay = SAME_LEAF_QUOTA_BACKOFF[min(same_leaf_retries, len(SAME_LEAF_QUOTA_BACKOFF) - 1)]
                        same_leaf_retries += 1
                        logger.warning(
                            "429 无其它候选，同叶子重试 %d/%d: %s (backoff %.1fs)",
                            same_leaf_retries, SAME_LEAF_QUOTA_RETRIES, leaf, delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    if not internal:
                        _mark_failure(config, message)
                if self.lifecycle:
                    self.lifecycle.finish(status="error", error=message, termination="error")
                raise

            if switched:
                continue
            _mark_success(config)
            if self.lifecycle:
                self.lifecycle.finish(status="ok", termination="completed")
            return
