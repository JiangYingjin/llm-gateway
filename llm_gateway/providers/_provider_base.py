"""Provider 共享工具：chunk 协议常量、SSE 行解码、错误处理、流日志。"""

import json
import logging
from typing import Callable, Iterator

import requests

from ..logging.stream_log import write_async as write_raw_stream_log

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# chunk 协议：provider.generate() 迭代产出 (value, type, usage) 三元组
#   value: 数据
#   type: 路由 key（见下方常量）
#   usage: dict | None，当前 token/cost 快照
# ---------------------------------------------------------------------------
CHUNK_CONTENT = "content"            # value: str, 文本 delta。gen() 收集用于日志
CHUNK_REASONING = "reasoning"        # value: str, 推理 delta。gen() 透传
CHUNK_IMAGES = "images"              # value: dict, 图片元数据。gen() 收集用于日志
CHUNK_TOOL_CALLS = "tool_calls"      # value: dict, 完整 tool_call。gen() 收集
CHUNK_TOOL_CALL_DELTA = "tool_call_delta"  # value: dict, 分片。gen() 透传
CHUNK_GENERATION_ID = "generation_id"  # value: str, 上游生成 ID。gen() 捕获


def decode_sse_line(line_bytes: bytes) -> str | None:
    """解码一个 SSE 行，返回 data 内容；非 data: 行返回 None。"""
    decoded = line_bytes.decode("utf-8", errors="replace")
    if decoded.startswith("data: "):
        return decoded[len("data: "):].strip()
    return None


def stream_log(
    provider_name: str, config: dict, model_name: str, upstream_url: str,
    request_body: dict, status_code: int = 200,
    raw_events: list | None = None, error_message: str = "",
    **extra: str,
) -> None:
    """统一的 write_raw_stream_log 封装。"""
    try:
        rid = str(config.get("_request_id") or "").strip() or None
        write_raw_stream_log(
            provider_name, request_id=rid, model=model_name,
            upstream_url=upstream_url, request_body=request_body,
            status_code=status_code, raw_events=raw_events or [],
            error_message=error_message or None,
            **extra,
        )
    except Exception:
        pass


def try_error_body(resp: requests.Response) -> list:
    """从非 200 响应提取 error body（仅用于日志）。"""
    try:
        return [resp.json()]
    except Exception:
        return [(resp.text or "")[:2000]]


def error_yield(provider_name: str, resp: requests.Response,
                config: dict, model_name: str, upstream_url: str,
                request_body: dict) -> str:
    """处理非 200 响应：日志 + stream_log + 返回错误消息。"""
    error_msg = f"{provider_name} API error ({resp.status_code}): "
    try:
        err = resp.json()
        error_msg += json.dumps(err, ensure_ascii=False)
    except Exception:
        error_msg += resp.text[:500] if resp.text else "Unknown error"
    logger.error("%s error: %s", provider_name, error_msg)
    stream_log(
        provider_name, config, model_name, upstream_url, request_body,
        status_code=resp.status_code, raw_events=try_error_body(resp),
        error_message=error_msg,
    )
    return error_msg


def iter_sse_json(
    resp: requests.Response,
    *,
    cancel_check: Callable[[], bool] | None = None,
    on_chunk: Callable[[dict], None] = None,
    on_done: Callable[[], None] = None,
) -> Iterator[dict]:
    """迭代 SSE 行，yield 已解析的 JSON chunk。
    
    可选的 cancel_check() 用于支持提前中止（OpenRouter _producer）。
    on_chunk / on_done 在 yield 前调用，用于收集 raw_events 等。
    """
    try:
        for line_bytes in resp.iter_lines():
            if cancel_check and cancel_check():
                resp.close()
                return
            data = decode_sse_line(line_bytes)
            if data is None:
                continue
            if data == "[DONE]":
                if on_done:
                    on_done()
                return
            if not data:
                continue
            chunk = json.loads(data)
            if on_chunk:
                on_chunk(chunk)
            yield chunk
    except (
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.ConnectionError,
        requests.exceptions.ReadTimeout,
    ) as e:
        raise StreamInterrupted(str(e)) from e


class StreamInterrupted(Exception):
    """SSE 流式被远程中断。"""
