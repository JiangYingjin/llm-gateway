"""OpenRouter SSE 流式处理共享函数，消除流式两路径重复。"""

import logging
from typing import Any, Callable, Dict

from ..config import USD_TO_CNY_EXCHANGE_RATE
from ._provider_base import (
    CHUNK_CONTENT, CHUNK_REASONING, CHUNK_IMAGES,
    CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_GENERATION_ID,
)
from .._redis import rd

logger = logging.getLogger(__name__)


def usage_from_chunk(c: dict | None, config: dict) -> dict:
    """从上游 chunk 提取 usage。统一语义：prompt_tokens = cache_read_tokens + input_tokens。"""
    if not c:
        return {}
    _u = c.get("usage", {})
    details = _u.get("prompt_tokens_details") or {}
    cache_read_tokens = int(
        details.get("cached_tokens")
        or _u.get("cached_tokens")
        or _u.get("cachedTokens")
        or 0
    )
    input_only = _u.get("input_tokens") if _u.get("input_tokens") is not None else _u.get("inputTokens")
    total_prompt = _u.get("prompt_tokens")
    if input_only is not None:
        input_tokens = int(input_only)
        prompt_tokens = input_tokens + cache_read_tokens
    else:
        prompt_tokens = int(total_prompt or 0)
        input_tokens = max(0, prompt_tokens - cache_read_tokens)
    out_toks = int(
        _u.get("completion_tokens")
        or _u.get("output_tokens")
        or _u.get("outputTokens")
        or 0
    )
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": out_toks,
        "cache_read_tokens": cache_read_tokens,
        "input_tokens": input_tokens,
    }
    ctd = _u.get("completion_tokens_details")
    if ctd:
        usage["completion_tokens_details"] = ctd
    rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
    cost_usd = _u.get("cost")
    if cost_usd is not None:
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
                input_usd = 0.0
                comp_usd = 0.0
        else:
            input_usd = float(input_usd)
            comp_usd = float(comp_usd)
        usage["cost_breakdown"] = {
            "total_usd": total_usd,
            "input_usd": input_usd,
            "completion_usd": comp_usd,
            "cache_read_usd": 0.0,
            "total_cny": total_usd * rate,
            "input_cny": input_usd * rate,
            "completion_cny": comp_usd * rate,
            "cache_read_cny": 0.0,
        }
        usage["cost"] = total_usd * rate
        cost_details["upstream_inference_cost_cny"] = total_usd * rate
        usage["cost_details"] = cost_details
    else:
        if config.get("pricing"):
            cb = config["pricing"](prompt_tokens, out_toks, cache_read_tokens)
            cache_read_usd = cb.get("cache_read_usd", 0)
            usage["cost_breakdown"] = {
                **cb,
                "total_cny": cb["total_usd"] * rate,
                "input_cny": cb["input_usd"] * rate,
                "completion_cny": cb["completion_usd"] * rate,
                "cache_read_cny": cache_read_usd * rate,
            }
            usage["cost"] = cb["total_usd"] * rate
            total_cny_fb = cb["total_usd"] * rate
            usage["cost_details"] = {
                "upstream_inference_cost": cb["total_usd"],
                "upstream_inference_prompt_cost": cb["input_usd"],
                "upstream_inference_completions_cost": cb["completion_usd"],
                "upstream_inference_cost_cny": total_cny_fb,
            }
        else:
            usage["cost_breakdown"] = {
                "total_usd": 0, "input_usd": 0, "completion_usd": 0,
                "cache_read_usd": 0, "total_cny": 0, "input_cny": 0,
                "completion_cny": 0, "cache_read_cny": 0,
            }
            usage["cost_details"] = {
                "upstream_inference_cost": 0, "upstream_inference_prompt_cost": 0,
                "upstream_inference_completions_cost": 0, "upstream_inference_cost_cny": 0,
            }
    return usage


def parse_delta_chunks(delta: dict, tool_calls_accumulator: dict, usage: dict, emit: Callable) -> None:
    """解析一个 SSE delta 的字段，通过 emit(value, type, usage) 发出结果。"""
    if delta.get("reasoning"):
        emit(delta["reasoning"], CHUNK_REASONING, usage)
    elif delta.get("reasoning_details"):
        for item in delta["reasoning_details"]:
            if (
                isinstance(item, dict)
                and item.get("type") == "reasoning.text"
                and item.get("text")
            ):
                emit(item["text"], CHUNK_REASONING, usage)
    if delta.get("content"):
        emit(delta["content"], CHUNK_CONTENT, usage)
    if delta.get("images"):
        emit(delta["images"], CHUNK_IMAGES, usage)
    if delta.get("tool_calls"):
        for d in delta["tool_calls"]:
            idx = d.get("index", len(tool_calls_accumulator))
            if idx not in tool_calls_accumulator:
                tool_calls_accumulator[idx] = {
                    "index": idx, "id": "", "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
            acc = tool_calls_accumulator[idx]
            if d.get("id"):
                acc["id"] = d["id"]
            if d.get("type"):
                acc["type"] = d["type"]
            if d.get("function"):
                fn = d["function"]
                if fn.get("name"):
                    acc["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    acc["function"]["arguments"] = (acc["function"]["arguments"] or "") + fn["arguments"]
            emit(d, CHUNK_TOOL_CALL_DELTA, usage)


def emit_done_tool_calls(tool_calls_accumulator: dict, last_chunk: dict | None, usage: dict, emit: Callable) -> None:
    """[DONE] 时发出累积的完整 tool_calls 对象。"""
    if last_chunk is None:
        return
    for idx in sorted(tool_calls_accumulator.keys()):
        acc = tool_calls_accumulator[idx]
        if acc.get("id") and acc.get("function", {}).get("name"):
            emit({
                "id": acc["id"],
                "type": acc.get("type", "function"),
                "function": {
                    "name": acc["function"]["name"],
                    "arguments": acc["function"]["arguments"] or "{}",
                },
                "index": idx,
                }, CHUNK_TOOL_CALLS, usage)
