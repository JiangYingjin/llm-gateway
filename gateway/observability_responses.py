"""原生 Responses 结果的观测提交。

请求执行和对外响应组装之外的 usage、生命周期、指标及日志提交集中在这里，避免
Responses adapter 自己维护一套观测旁路。该模块只接收已经聚合好的原生结果事实。
"""

from __future__ import annotations

import logging
import time

from .logging.completions import write_async as write_chat_log_mongo
from .logging.usage import write_async as write_usage_log
from .observability import RequestContext, RequestLifecycle, record_metric
from .providers.base import stream_log
from .providers.openai_responses import _attach_pricing, usage_from_responses
from .settings import resolve_leaf_model
from .upstream_health import mark_endpoint_failure as up_mark_failure
from .upstream_health import mark_endpoint_success as up_mark_success


logger = logging.getLogger(__name__)


def _response_summary(
    response: dict,
    text_parts: list[str],
    reasoning_parts: list[str],
    tool_calls: list[dict],
):
    """提取原生 Responses 结果供用量/请求日志使用，不修改对外响应。"""
    content = ""
    reasoning = ""
    calls = []
    for item in response.get("output") or []:
        if not isinstance(item, dict):
            continue
        typ = item.get("type")
        if typ == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    content += str(part.get("text") or "")
        elif typ == "reasoning":
            for part in item.get("summary") or []:
                if isinstance(part, dict):
                    reasoning += str(part.get("text") or part.get("summary_text") or "")
        elif typ == "function_call":
            calls.append({
                "id": item.get("id", ""),
                "call_id": item.get("call_id", ""),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", ""),
                },
            })
    if not content:
        content = "".join(text_parts)
    if not reasoning:
        reasoning = "".join(reasoning_parts)
    if not calls:
        calls = list(tool_calls)
    return content, reasoning, calls


def _native_usage(response: dict, config: dict) -> dict:
    usage = usage_from_responses(response.get("usage") or {})
    return _attach_pricing(usage, config) if usage else {}


def record_native_response(
    *,
    rid: str,
    data: dict,
    config: dict,
    provider_name: str,
    preset: str,
    upstream_url: str,
    payload: dict,
    raw_events: list,
    status: str,
    error: str,
    start: float,
    ttft: float | None,
    response: dict,
    text_parts: list[str],
    reasoning_parts: list[str],
    tool_calls: list[dict],
    generation_id: str = "",
    lifecycle: RequestLifecycle | None = None,
    health_marked: bool = True,
    chunks_count: int = 0,
    stream_duration: float | None = None,
) -> None:
    """收口一次原生 Responses 请求的生命周期和持久化观测。"""
    usage = _native_usage(response, config)
    elapsed = round(max(0.0, time.time() - start), 3)
    content, reasoning, calls = _response_summary(
        response, text_parts, reasoning_parts, tool_calls,
    )
    leaf = resolve_leaf_model(data.get("model", ""), config.get("_leaf_model", ""))
    if leaf and health_marked:
        if status == "ok":
            up_mark_success(leaf)
        else:
            up_mark_failure(leaf, error or "")
    transport = "sse" if raw_events and payload.get("stream") else "http"
    if lifecycle is None:
        lifecycle = RequestLifecycle(RequestContext(
            request_id=rid,
            model=data.get("model", ""),
            route_model=data.get("model", ""),
            requested_protocol="openai-responses",
            client_surface="responses",
            transport=transport,
        ))
    if lifecycle.ctx.attempt == 0:
        lifecycle.begin_attempt(config, protocol=provider_name, transport=transport)
    ctx = lifecycle.finish(
        status=status,
        error=error,
        termination="error" if status != "ok" else "completed",
        usage=usage,
        elapsed=elapsed,
        ttft=ttft,
        generation_id=generation_id,
    )
    record_metric(ctx)
    if usage and usage.get("prompt_tokens") is not None:
        try:
            cb = usage.get("cost_breakdown") or {}
            comp_tok = usage.get("completion_tokens", 0) or 0
            cpu = cb.get("input_usd", 0) + cb.get("cache_read_usd", 0)
            image_tokens = (usage.get("completion_tokens_details") or {}).get(
                "image_tokens", 0,
            ) or 0
            tps = None
            # 优雅流式 TPS 计算（Token 区间采样 + 物理特征判定）：
            # 1. 若提供了流内采样数据（stream_duration 与 chunks_count）：
            #    必须分块数 > 2 且首末 chunk 存在物理时间差（>= 0.05s），才算真流式
            # 2. 兜底回退：若未传入 stream_duration（如历史兼容调用），则用 elapsed - ttft
            if comp_tok > 0 and ttft is not None:
                if chunks_count > 0:
                    if chunks_count > 2 and stream_duration is not None and stream_duration >= 0.05:
                        calc_tps = round(comp_tok / stream_duration, 3)
                        if calc_tps <= 1500:
                            tps = calc_tps
                elif elapsed is not None:
                    gen_time = elapsed - ttft
                    if gen_time >= 0.1:
                        calc_tps = round(comp_tok / gen_time, 3)
                        if calc_tps <= 1500:
                            tps = calc_tps
            write_usage_log(
                model_name=data.get("model", ""),
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=comp_tok,
                ttft=ttft,
                elapsed_time=elapsed,
                tps=tps,
                cost_usd=cb.get("total_usd", 0),
                cost_prompt_usd=cpu,
                cost_completion_usd=cb.get("completion_usd", 0),
                request_id=rid,
                cache_read_tokens=usage.get("cache_read_tokens", 0),
                log_type="image_generation" if image_tokens > 0 else "",
                leaf_model=leaf,
                status=status if status in ("ok", "error") else "ok",
            )
        except Exception as exc:  # noqa: BLE001
            # 观测失败不应阻塞 Responses 主链路。
            logger.warning("native usage_log.write failed: %s", exc)

    write_chat_log_mongo(
        request_id=rid,
        model=data.get("model", ""),
        request_body=data,
        response_content=content,
        response_reasoning=reasoning,
        response_usage=usage,
        response_tool_calls=calls,
        response_images=[],
        elapsed=elapsed,
        ttft=ttft,
        status=status,
        provider=provider_name,
        preset=preset,
        generation_id=generation_id or None,
        leaf_model=leaf,
        error_message=error or None,
        requested_protocol=lifecycle.ctx.requested_protocol,
        leaf_protocol=lifecycle.ctx.leaf_protocol,
        conversion_mode=lifecycle.ctx.conversion_mode,
        conversion_loss=lifecycle.ctx.conversion_loss,
        attempts=lifecycle.snapshot_attempts(),
        failover_count=lifecycle.ctx.failover_count,
        termination=lifecycle.ctx.termination,
        transport=lifecycle.ctx.transport,
        client_surface=lifecycle.ctx.client_surface,
    )
    stream_log(
        "openai-responses-native",
        config,
        config.get("model_name", ""),
        upstream_url,
        payload,
        status_code=200 if status == "ok" else 500,
        raw_events=raw_events,
        error_message=error,
    )
