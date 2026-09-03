import json, logging
from typing import AsyncIterator, Callable, Iterator, Tuple
import httpx
import requests
from ..logging.stream_log import write_async as write_raw_stream_log

logger = logging.getLogger(__name__)

CHUNK_CONTENT = "content"
CHUNK_REASONING = "reasoning"
CHUNK_IMAGES = "images"
CHUNK_TOOL_CALLS = "tool_calls"
CHUNK_TOOL_CALL_DELTA = "tool_call_delta"
CHUNK_GENERATION_ID = "generation_id"
CHUNK_UPSTREAM_ERROR = "upstream_error"


def decode_sse_line(line_bytes: bytes) -> str | None:
    decoded = line_bytes.decode("utf-8", errors="replace")
    if decoded.startswith("data: "):
        return decoded[len("data: "):].strip()
    return None


def stream_log(provider_name: str, config: dict, model_name: str, upstream_url: str,
               request_body: dict, status_code: int = 200,
               raw_events: list | None = None, error_message: str = "", **extra) -> None:
    try:
        rid = str(config.get("_request_id") or "").strip() or None
        write_raw_stream_log(provider=provider_name, model=model_name, upstream_url=upstream_url,
                             request_body=request_body, status_code=status_code,
                             raw_events=raw_events or [], error_message=error_message or None,
                             request_id=rid, **extra)
    except Exception:
        pass


def try_error_body(resp: requests.Response) -> list:
    try:
        return [resp.json()]
    except Exception:
        return [(resp.text or "")[:2000]]


def error_yield(provider_name: str, resp: requests.Response,
                config: dict, model_name: str, upstream_url: str, request_body: dict) -> str:
    error_msg = f"{provider_name} API error ({resp.status_code}): "
    try:
        err = resp.json()
        error_msg += json.dumps(err, ensure_ascii=False)
    except Exception:
        error_msg += resp.text[:500] if resp.text else "Unknown error"
    logger.error("%s error: %s", provider_name, error_msg)
    stream_log(provider_name, config, model_name, upstream_url, request_body,
               status_code=resp.status_code, raw_events=try_error_body(resp), error_message=error_msg)
    return error_msg


def emit_error(msg: str) -> Iterator[Tuple[str, str, dict]]:
    """产出内容错误帧（P2 起为内部事件流兼容签名，调用方按需转换为 Event 或三元组）。"""
    yield (f"\n\n{msg}", "content", {"completion_tokens": 0, "prompt_tokens": 0})


def _force_close_resp(resp) -> None:
    """强制中断 requests 流式响应：仅 resp.close() 不会让阻塞中的 iter_lines 退出，
    必须同时关闭底层 raw io，使正在进行的 read 立即抛异常。"""
    try:
        resp.close()
    except Exception:
        pass
    raw = getattr(resp, "raw", None)
    if raw is not None:
        try:
            raw.close()
        except Exception:
            pass


def iter_sse_json(resp: requests.Response, *, cancel_check: Callable[[], bool] | None = None,
                  on_chunk: Callable[[dict], None] = None, on_done: Callable[[], None] = None) -> Iterator[dict]:
    try:
        for line_bytes in resp.iter_lines():
            if cancel_check and cancel_check():
                _force_close_resp(resp)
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
    except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
            requests.exceptions.ReadTimeout, requests.exceptions.StreamConsumedError) as e:
        raise StreamInterrupted(str(e)) from e
    except (AttributeError, ValueError, OSError) as e:
        # requests 底层流解析崩溃（如 self.fp 为 None 的 AttributeError、
        # JSON 解析失败、socket 已关闭等）→ 统一视为流被中断
        raise StreamInterrupted(str(e)) from e


async def aiter_sse_json(resp: httpx.Response, *, on_chunk: Callable[[dict], None] | None = None,
                         on_done: Callable[[], None] | None = None) -> AsyncIterator[dict]:
    """异步版 SSE 迭代器（httpx.AsyncClient 流式响应）。

    httpx aiter_lines() 返回已解码 str（非 bytes），无需再 decode。
    task 取消（客户端断开 / TTFT 超时）时 CancelledError 直接穿透传播，
    async 生成器随之外层 aclose → AsyncClient 关闭底层连接，干净取消。
    """
    try:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):].strip()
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
    except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout,
            httpx.ConnectError, httpx.StreamConsumed) as e:
        raise StreamInterrupted(str(e)) from e
    except (AttributeError, ValueError, OSError) as e:
        raise StreamInterrupted(str(e)) from e


class StreamInterrupted(Exception):
    """SSE 流式被远程中断。"""
