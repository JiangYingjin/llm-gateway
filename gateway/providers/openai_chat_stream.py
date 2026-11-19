import logging
import time
from typing import Any, Callable, Dict
from ..settings import USD_TO_CNY_EXCHANGE_RATE
from ..redis import rd
from .base import CHUNK_CONTENT, CHUNK_REASONING, CHUNK_IMAGES, CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA

logger = logging.getLogger(__name__)

# 汇率进程内缓存：usage_from_chunk 在**每个 SSE chunk** 上被调用，原来每次都做
# 同步 Redis GET（0.08ms/次）。单请求 20-50 个 chunk 尚可，但并发流式下会在
# event loop 上串行累积。汇率变化以分钟计，60s 缓存足够；Redis 异常时回退常量。
_RATE_TTL = 60.0
_rate_cache: tuple[float, float] | None = None


def _exchange_rate() -> float:
    global _rate_cache
    now = time.monotonic()
    if _rate_cache is not None and now - _rate_cache[0] < _RATE_TTL:
        return _rate_cache[1]
    try:
        rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
    except Exception:  # noqa: BLE001
        rate = USD_TO_CNY_EXCHANGE_RATE
    _rate_cache = (now, rate)
    return rate


def usage_from_chunk(c: dict | None, config: dict) -> dict:
    if not c:
        return {}
    _u = c.get("usage") or {}
    details = _u.get("prompt_tokens_details") or {}
    cache_read_tokens = int(details.get("cached_tokens") or _u.get("cached_tokens") or _u.get("cachedTokens") or 0)
    cache_write_tokens = int(details.get("cache_write_tokens") or _u.get("cache_write_tokens") or 0)
    input_only = _u.get("input_tokens") if _u.get("input_tokens") is not None else _u.get("inputTokens")
    total_prompt = _u.get("prompt_tokens")
    if input_only is not None:
        input_tokens = int(input_only)
        prompt_tokens = input_tokens + cache_read_tokens
    else:
        prompt_tokens = int(total_prompt or 0)
        input_tokens = max(0, prompt_tokens - cache_read_tokens)
    out_toks = int(_u.get("completion_tokens") or _u.get("output_tokens") or _u.get("outputTokens") or 0)
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_toks,
             "cache_read_tokens": cache_read_tokens, "cache_write_tokens": cache_write_tokens,
             "input_tokens": input_tokens}
    ctd = _u.get("completion_tokens_details")
    if ctd:
        usage["completion_tokens_details"] = ctd
    rate = _exchange_rate()
    try:
        cost_usd = _u.get("cost")
        has_cost = cost_usd is not None and float(cost_usd) > 0
    except Exception:
        has_cost = False
    if has_cost:
        total_usd = float(cost_usd)
        cost_details = _u.get("cost_details") or {}
        input_usd = cost_details.get("upstream_inference_prompt_cost")
        comp_usd = cost_details.get("upstream_inference_completions_cost")
        if input_usd is None or comp_usd is None:
            total_toks = prompt_tokens + out_toks
            if total_toks > 0:
                input_usd = total_usd * prompt_tokens / total_toks
                comp_usd = total_usd * out_toks / total_toks
            else:
                input_usd = 0.0; comp_usd = 0.0
        else:
            input_usd = float(input_usd); comp_usd = float(comp_usd)
        usage["cost_breakdown"] = {"total_usd": total_usd, "input_usd": input_usd, "completion_usd": comp_usd,
                                    "cache_read_usd": 0.0, "total_cny": total_usd * rate,
                                    "input_cny": input_usd * rate, "completion_cny": comp_usd * rate,
                                    "cache_read_cny": 0.0}
        usage["cost"] = total_usd * rate
        cost_details["upstream_inference_cost_cny"] = total_usd * rate
        usage["cost_details"] = cost_details
    else:
        if config.get("pricing"):
            if config.get("pricing_cache_write_tokens"):
                cb = config["pricing"](prompt_tokens, out_toks, cache_read_tokens, cache_write_tokens)
            else:
                cb = config["pricing"](prompt_tokens, out_toks, cache_read_tokens)
            cr_usd = cb.get("cache_read_usd", 0)
            usage["cost_breakdown"] = {**cb, "total_cny": cb["total_usd"] * rate,
                                        "input_cny": cb["input_usd"] * rate,
                                        "completion_cny": cb["completion_usd"] * rate,
                                        "cache_read_cny": cr_usd * rate}
            usage["cost"] = cb["total_usd"] * rate
            tcf = cb["total_usd"] * rate
            usage["cost_details"] = {"upstream_inference_cost": cb["total_usd"],
                                      "upstream_inference_prompt_cost": cb["input_usd"],
                                      "upstream_inference_completions_cost": cb["completion_usd"],
                                      "upstream_inference_cost_cny": tcf}
        else:
            usage["cost_breakdown"] = {"total_usd": 0, "input_usd": 0, "completion_usd": 0, "cache_read_usd": 0,
                                        "total_cny": 0, "input_cny": 0, "completion_cny": 0, "cache_read_cny": 0}
            usage["cost_details"] = {"upstream_inference_cost": 0, "upstream_inference_prompt_cost": 0,
                                      "upstream_inference_completions_cost": 0, "upstream_inference_cost_cny": 0}
    # OpenRouter 在带 usage 的那一帧顶层返回实际服务的上游供应商（如 Alibaba / PrimeIntellect）。
    # 只进内部日志，不进 normalize_usage（避免改变对客户端的响应契约）。
    upstream_provider = c.get("provider") or c.get("provider_name")
    if upstream_provider:
        usage["upstream_provider"] = upstream_provider
    return usage


def parse_delta_chunks(delta: dict, tool_calls_accumulator: dict, usage: dict, emit: Callable) -> None:
    if delta.get("reasoning"):
        emit(delta["reasoning"], CHUNK_REASONING, usage)
    elif delta.get("reasoning_details"):
        for item in delta["reasoning_details"]:
            if isinstance(item, dict) and item.get("type") == "reasoning.text" and item.get("text"):
                emit(item["text"], CHUNK_REASONING, usage)
    elif delta.get("reasoning_content"):
        emit(delta["reasoning_content"], CHUNK_REASONING, usage)
    if delta.get("content"):
        emit(delta["content"], CHUNK_CONTENT, usage)
    if delta.get("images"):
        emit(delta["images"], CHUNK_IMAGES, usage)
    if delta.get("tool_calls"):
        for d in delta["tool_calls"]:
            idx = d.get("index", len(tool_calls_accumulator))
            if idx not in tool_calls_accumulator:
                tool_calls_accumulator[idx] = {"index": idx, "id": "", "type": "function",
                                                "function": {"name": "", "arguments": ""}}
            acc = tool_calls_accumulator[idx]
            if d.get("id"): acc["id"] = d["id"]
            if d.get("type"): acc["type"] = d["type"]
            if d.get("function"):
                fn = d["function"]
                if fn.get("name"): acc["function"]["name"] = fn["name"]
                if fn.get("arguments"): acc["function"]["arguments"] = (acc["function"]["arguments"] or "") + fn["arguments"]
            emit(d, CHUNK_TOOL_CALL_DELTA, usage)


def emit_done_tool_calls(tool_calls_accumulator: dict, last_chunk: dict | None, usage: dict, emit: Callable) -> None:
    if last_chunk is None:
        return
    for idx in sorted(tool_calls_accumulator.keys()):
        acc = tool_calls_accumulator[idx]
        if acc.get("id") and acc.get("function", {}).get("name"):
            emit({"id": acc["id"], "type": acc.get("type", "function"),
                  "function": {"name": acc["function"]["name"], "arguments": acc["function"]["arguments"] or "{}"},
                  "index": idx}, CHUNK_TOOL_CALLS, usage)
