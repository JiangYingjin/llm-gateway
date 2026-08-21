import asyncio
import json
from starlette.responses import Response, StreamingResponse


def normalize_usage(usage: dict | None) -> dict:
    if not usage:
        return {"total_tokens": 0, "prompt_tokens": 0, "input_tokens": 0, "completion_tokens": 0,
                "cache_read_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}
    prompt = usage.get("prompt_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    cache_read = usage.get("cache_read_tokens", 0) or 0
    input_tokens = usage.get("input_tokens") or (prompt - cache_read)
    result = {"total_tokens": prompt + completion, "prompt_tokens": prompt, "input_tokens": input_tokens,
              "completion_tokens": completion, "cache_read_tokens": cache_read,
              "prompt_tokens_details": {"cached_tokens": cache_read}}
    ctd = usage.get("completion_tokens_details")
    if ctd:
        cleaned = {k: v for k, v in ctd.items() if v}
        if cleaned:
            result["completion_tokens_details"] = cleaned
    if "cost_details" in usage:
        result["cost_details"] = usage["cost_details"]
    return result


def chunk_type(chunk_id):
    from .providers.base import CHUNK_CONTENT
    return chunk_id


class ChatResponse:

    def stream(self, _iter) -> StreamingResponse:
        from .providers.base import (CHUNK_CONTENT, CHUNK_REASONING, CHUNK_IMAGES,
                                      CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_GENERATION_ID)

        def generate():
            has_tool_calls = False
            _generation_id = None
            try:
                for chunk in _iter:
                    if len(chunk) == 3:
                        value, typ, usage = chunk
                    elif len(chunk) == 2:
                        value, typ = chunk
                        usage = None
                    elif len(chunk) == 1:
                        value = chunk[0]
                        typ = "content"
                        usage = None
                    else:
                        raise ValueError(f"Invalid chunk: {chunk}")
                    if typ in (CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA):
                        has_tool_calls = True
                    if typ == CHUNK_GENERATION_ID:
                        _generation_id = value
                        continue
                    if typ == CHUNK_TOOL_CALLS:
                        delta = {"choices": [{"delta": {"tool_calls": value if isinstance(value, list) else [value]}}]}
                    elif typ == CHUNK_TOOL_CALL_DELTA:
                        delta = {"choices": [{"delta": {"tool_calls": [value]}}]}
                    elif typ == CHUNK_IMAGES:
                        delta = {"choices": [{"delta": {"images": value}}]}
                    elif typ == CHUNK_REASONING:
                        # 兼容不同客户端：OpenAI 官方字段 reasoning_content（KiloCode/AI SDK 只认它），
                        # 同时保留 reasoning（早期客户端/jchat 用）。双字段同值。
                        delta = {"choices": [{"delta": {"reasoning_content": value, "reasoning": value}}]}
                    else:
                        delta = {"choices": [{"delta": {typ: value}}]}
                    if usage:
                        delta["usage"] = normalize_usage(usage)
                    yield f"data: {json.dumps(delta, ensure_ascii=False)}\n\n"
                finish_reason = "tool_calls" if has_tool_calls else "stop"
                last_event = {'choices': [{'delta': {}, 'finish_reason': finish_reason}]}
                if _generation_id:
                    last_event['generation_id'] = _generation_id
                yield f"data: {json.dumps(last_event, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                getattr(_iter, "close", lambda: None)()

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def stream_async(self, _iter) -> StreamingResponse:
        """async 生成器版流式响应（高并发路径）。

        与 stream() 的区别：body 迭代用 async for（每 chunk 在 event loop await 一次 queue），
        不占用线程池的逐 chunk 往返；配合 chat._sync_gen_to_async，客户端断开时 aclose
        触发底层 StreamWithClose.close → cancel event → provider 提前关流、线程快速回收。
        """
        from .providers.base import (CHUNK_CONTENT, CHUNK_REASONING, CHUNK_IMAGES,
                                      CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_GENERATION_ID)

        async def generate():
            has_tool_calls = False
            _generation_id = None
            try:
                async for chunk in _iter:
                    if len(chunk) == 3:
                        value, typ, usage = chunk
                    elif len(chunk) == 2:
                        value, typ = chunk
                        usage = None
                    elif len(chunk) == 1:
                        value = chunk[0]
                        typ = "content"
                        usage = None
                    else:
                        raise ValueError(f"Invalid chunk: {chunk}")
                    if typ in (CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA):
                        has_tool_calls = True
                    if typ == CHUNK_GENERATION_ID:
                        _generation_id = value
                        continue
                    if typ == CHUNK_TOOL_CALLS:
                        delta = {"choices": [{"delta": {"tool_calls": value if isinstance(value, list) else [value]}}]}
                    elif typ == CHUNK_TOOL_CALL_DELTA:
                        delta = {"choices": [{"delta": {"tool_calls": [value]}}]}
                    elif typ == CHUNK_IMAGES:
                        delta = {"choices": [{"delta": {"images": value}}]}
                    elif typ == CHUNK_REASONING:
                        # 兼容不同客户端：OpenAI 官方字段 reasoning_content（KiloCode/AI SDK 只认它），
                        # 同时保留 reasoning（早期客户端/jchat 用）。双字段同值。
                        delta = {"choices": [{"delta": {"reasoning_content": value, "reasoning": value}}]}
                    else:
                        delta = {"choices": [{"delta": {typ: value}}]}
                    if usage:
                        delta["usage"] = normalize_usage(usage)
                    yield f"data: {json.dumps(delta, ensure_ascii=False)}\n\n"
                finish_reason = "tool_calls" if has_tool_calls else "stop"
                last_event = {'choices': [{'delta': {}, 'finish_reason': finish_reason}]}
                if _generation_id:
                    last_event['generation_id'] = _generation_id
                yield f"data: {json.dumps(last_event, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                aclose = getattr(_iter, "aclose", None)
                if aclose:
                    try:
                        # 客户端断开时 Starlette 的 cancel_scope 会取消本 task，finally 里的
                        # 裸 await 会立即抛 CancelledError（except Exception 捕不到）。
                        # 用 shield 保护 aclose 完整执行：pump 的 finally 才会 set stop +
                        # StreamWithClose.close（cancel event），producer 线程才能及时回收。
                        await asyncio.shield(aclose())
                    except BaseException:
                        pass

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def json_response(self, content: str, usage: dict | None, tool_calls: list | None = None,
                      request_id: str = "", images: list | None = None, generation_id: str | None = None,
                      reasoning: str = "") -> Response:
        msg = {"role": "assistant", "content": content or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if images:
            msg["images"] = images
        if reasoning:
            msg["reasoning"] = reasoning
            msg["reasoning_content"] = reasoning  # OpenAI 官方兼容字段（KiloCode/AI SDK 认它）
        finish_reason = "tool_calls" if tool_calls else "stop"
        body = {"id": f"chatcmpl-{request_id}" if request_id else "chatcmpl-unknown", "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": normalize_usage(usage)}
        if generation_id:
            body["generation_id"] = generation_id
        return Response(json.dumps(body, ensure_ascii=False), media_type="application/json; charset=utf-8")
