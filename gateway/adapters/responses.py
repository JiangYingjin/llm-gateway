"""OpenAI Responses API 代理 — 完整 SSE 协议"""

from __future__ import annotations
import json
import logging
import time
import uuid
from starlette.responses import Response, StreamingResponse
from ..chat import ChatCompletions
from ..logging.usage import gen_request_id
from ..observability import RequestContext, RequestLifecycle
from ..ir import (
    chat_response_to_responses,
    request_to_chat,
    responses_to_request,
    responses_tools_to_chat,
)
from ..providers.channel import resolve_channel
from ..providers.openai_responses import (
    OpenAIResponsesProtocol,
    UpstreamHTTPError,
)
from ..request_executor import RequestExecutor
from ..responses_native import NativeResponsesAccumulator
from ..observability_responses import record_native_response as _native_log

logger = logging.getLogger(__name__)


class ResponseConversionError(ValueError):
    """Responses 兼容转换无法安全完成。"""


def _encode_responses_for_chat(data: dict, *, strict: bool = True):
    """统一完成 Responses → Canonical IR → Chat 的请求编码。

    strict=True（默认）：任何无法由 Chat 表达的 item 均拒绝（用于真正落到
    Chat 兼容面的请求，避免静默丢失上下文）。
    strict=False：仅用于路由探测——native Responses 叶子本会透传原始请求，
    转换只为选叶子，item_reference 等原生概念可跳过而不影响路由结果。
    """
    encoded = request_to_chat(responses_to_request(data), strict=strict)
    if encoded.diagnostics:
        logger.warning(
            "Responses 兼容转换诊断: %s",
            "; ".join(d.message for d in encoded.diagnostics),
        )
    errors = [d for d in encoded.diagnostics if d.severity == "error"]
    if errors:
        raise ResponseConversionError(
            "Responses 请求包含 Chat 兼容层无法表达的 item："
            + "；".join(d.message for d in errors)
        )
    return encoded


def _response_tools_to_chat(tools):
    """仅为路由探测把 Responses tools 转成内部 Chat 工具形态。

    该转换只用于选择叶子上游；真正发送到 Responses 上游时仍使用原始
    `tools` 字段，不会经过此兼容表示。
    """
    return responses_tools_to_chat(tools)


def _route_response(data: dict, auth: str):
    """复用现有模型路由，但不改变原始 Responses 请求。

    路由探测只关心「模型名 → 叶子」选择；native Responses 叶子（kimi/ds/codex 等）
    的请求会原样透传，不需要 Chat 表达，故此处用宽松转换（strict=False）——
    item_reference 等原生续聊 item 跳过即可，不应阻塞路由。
    """
    route_body = _encode_responses_for_chat(data, strict=False).body
    messages = route_body["messages"]
    route_body["stream"] = bool(data.get("stream", False))
    for key in ("temperature", "reasoning", "session_id", "user_id"):
        if key in data:
            route_body[key] = data[key]
    cc = ChatCompletions.from_body(route_body, auth)
    # 路由阶段按 Responses 客户端协议偏好候选；兼容入口稍后才把请求编码为 Chat。
    cc._routing_protocol = "openai-responses"
    provider, config, provider_name, preset = cc._route_request(
        messages, cc._requires_web_search(cc.prompt), cc._extract_request_params())
    return cc, provider, config, provider_name, preset


def _native_call_error(result) -> str | None:
    """从已完整读取的原生 Responses HTTP 结果提取可供执行器分类的错误。"""
    try:
        status = int(result[0])
    except (IndexError, TypeError, ValueError):
        return "Responses 上游返回了无效的 HTTP 结果"
    return f"Responses 上游 HTTP {status}" if status >= 400 else None


def _native_stream_error(chunk: dict) -> str | None:
    """提取原生 Responses SSE 中的失败事件，供 RequestExecutor 分类。"""
    typ = str(chunk.get("type") or "")
    response = chunk.get("response") or {}
    status = str(response.get("status") or "").lower()
    is_error = (
        typ == "error"
        or typ.endswith((".error", ".failed", ".cancelled"))
        or status in {"failed", "cancelled", "error"}
    )
    if not is_error:
        return None
    error = response.get("error") or chunk.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else str(error)
    code = error.get("code") if isinstance(error, dict) else None
    if code and str(code) not in message:
        message = f"HTTP {code}: {message}" if str(code).isdigit() else f"{message} ({code})"
    return message or f"Responses SSE error event: {typ or status or 'unknown'}"


def _native_stream_has_output(chunk: dict) -> bool:
    """判断 Responses SSE 是否已经向客户端暴露了不可安全重放的事件。

    ``response.created`` 等控制事件虽然没有正文，也携带 response identity；一旦发出，
    再切换候选会让客户端看到两个 response id，因此同样禁止重放。只有尚未发出任何
    非错误事件时，建连/首事件失败才允许 failover。
    """
    return bool(chunk.get("type")) and _native_stream_error(chunk) is None


async def _collect_stream_as_response(chunks):
    """把仅支持流式的 Codex Responses 上游聚合为非流式响应。

    这是传输能力适配：上游仍使用原生 Responses SSE，只有客户端明确要求
    `stream=false` 时才在网关边界聚合，不走 Chat Completions。
    """
    accumulator = NativeResponsesAccumulator(_native_stream_error)
    async for chunk in chunks:
        accumulator.consume(chunk)
    result = accumulator.finalize()
    return (
        result.response,
        result.raw_events,
        result.text_parts,
        result.reasoning_parts,
        result.tool_calls,
        result.generation_id,
        result.error,
    )


async def _native_nonstream(request, data, provider, config, provider_name, preset,
                            create_provider=None, affinity_key=None):
    rid = gen_request_id()
    config = resolve_channel(dict(config))
    config["_request_id"] = rid
    start = time.time()
    lifecycle = RequestLifecycle(RequestContext(
        request_id=rid,
        model=data.get("model", ""),
        route_model=data.get("model", ""),
        requested_protocol="openai-responses",
        client_surface="responses",
        transport="sse" if config.get("oauth_provider") else "http",
    ))
    if create_provider is None:
        def create_provider(_protocol, _config):
            return provider
    if affinity_key is None:
        def affinity_key():
            return None
    executor = RequestExecutor(
        provider, config, config, create_provider, affinity_key, lifecycle=lifecycle,
    )
    if config.get("oauth_provider"):
        active_config = config
        active_provider_name = provider_name
        try:
            async def raw_stream(current_provider, current_config):
                async for chunk in current_provider.raw_stream(current_config, data):
                    yield chunk

            (response, raw_events, text_parts, reasoning_parts,
             tool_calls, generation_id, error) = await _collect_stream_as_response(
                executor.execute_raw_stream(
                    raw_stream,
                    model=data.get("model", ""),
                    error_from_chunk=_native_stream_error,
                    has_output=_native_stream_has_output,
                )
            )
            active_config = executor.current_config or active_config
            active_provider_name = executor.current_provider_name or active_provider_name
        except Exception as exc:  # noqa: BLE001
            response, raw_events, text_parts, reasoning_parts, tool_calls = {}, [], [], [], []
            generation_id, error = "", f"Responses 上游请求失败：{exc}"
            active_config = executor.current_config or active_config
            active_provider_name = executor.current_provider_name or active_provider_name
        _native_log(rid=rid, data=data, config=active_config, provider_name=active_provider_name,
                    preset=preset, upstream_url=_native_upstream_url(active_config),
                    payload={**data, "model": active_config.get("model_name", data.get("model")),
                             "stream": True}, raw_events=raw_events,
                    status="error" if error else "ok", error=error, start=start,
                    ttft=None, response=response, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, tool_calls=tool_calls,
                    generation_id=generation_id, lifecycle=lifecycle,
                    health_marked=False)
        if error:
            return Response(error, status_code=502,
                            media_type="text/plain; charset=utf-8",
                            headers={"X-Request-Id": rid})
        return Response(json.dumps(response, ensure_ascii=False),
                        media_type="application/json; charset=utf-8",
                        headers={"X-Request-Id": rid})
    try:
        result = await executor.execute_call(
            lambda current_provider, current_config: current_provider.raw_call(current_config, data),
            model=data.get("model", ""),
            error_from_result=_native_call_error,
        )
        status, headers, content, payload, upstream_url = result
        actual_config = executor.current_config or config
        actual_provider_name = executor.current_provider_name or provider_name
    except Exception as exc:  # noqa: BLE001
        error = f"Responses 上游请求失败：{exc}"
        _native_log(rid=rid, data=data, config=executor.current_config or config,
                    provider_name=executor.current_provider_name or provider_name,
                    preset=preset, upstream_url="", payload=data, raw_events=[],
                    status="error", error=error, start=start, ttft=None, response={},
                    text_parts=[], reasoning_parts=[], tool_calls=[], lifecycle=lifecycle,
                    health_marked=False)
        return Response(error, status_code=502, media_type="text/plain; charset=utf-8",
                        headers={"X-Request-Id": rid})

    try:
        response = json.loads(content)
    except (TypeError, ValueError):
        response = {}
    error = ""
    if status >= 400:
        error = f"Responses 上游 HTTP {status}"
    _native_log(rid=rid, data=data, config=actual_config, provider_name=actual_provider_name,
                preset=preset, upstream_url=upstream_url, payload=payload,
                raw_events=[response] if response else [], status="error" if error else "ok",
                error=error, start=start, ttft=None, response=response,
                text_parts=[], reasoning_parts=[], tool_calls=[],
                generation_id=str(response.get("id") or ""), lifecycle=lifecycle,
                health_marked=False)
    response_headers = {"X-Request-Id": rid}
    content_type = headers.get("content-type")
    if content_type:
        response_headers["Content-Type"] = content_type
    return Response(content, status_code=status, headers=response_headers)


async def _native_stream(request, data, provider, config, provider_name, preset,
                         create_provider=None, affinity_key=None):
    rid = gen_request_id()
    config = resolve_channel(dict(config))
    config["_request_id"] = rid
    start = time.time()
    accumulator = NativeResponsesAccumulator(_native_stream_error)
    state = {
        "status": "ok",
        "error": "",
        "ttft": None,
        "completed": False,
        "chunks_count": 0,
        "t_first_chunk": None,
        "t_last_chunk": None,
    }
    lifecycle = RequestLifecycle(RequestContext(
        request_id=rid,
        model=data.get("model", ""),
        route_model=data.get("model", ""),
        requested_protocol="openai-responses",
        client_surface="responses",
        transport="sse",
    ))
    if create_provider is None:
        def create_provider(_protocol, _config):
            return provider
    if affinity_key is None:
        def affinity_key():
            return None
    executor = RequestExecutor(
        provider, config, config, create_provider, affinity_key, lifecycle=lifecycle,
    )
    active_config = config
    active_provider_name = provider_name

    async def generate():
        nonlocal active_config, active_provider_name
        try:
            async def raw_stream(current_provider, current_config):
                async for chunk in current_provider.raw_stream(current_config, data):
                    yield chunk

            async for chunk in executor.execute_raw_stream(
                raw_stream,
                model=data.get("model", ""),
                error_from_chunk=_native_stream_error,
                has_output=_native_stream_has_output,
            ):
                active_config = executor.current_config or active_config
                active_provider_name = executor.current_provider_name or active_provider_name
                accumulator.consume(chunk)
                typ = str(chunk.get("type") or "")
                now_chunk = time.time()
                if typ in {
                    "response.output_text.delta", "response.reasoning_summary_text.delta",
                    "response.reasoning.delta", "response.function_call_arguments.delta",
                }:
                    state["chunks_count"] += 1
                    if state["t_first_chunk"] is None:
                        state["t_first_chunk"] = now_chunk
                    state["t_last_chunk"] = now_chunk
                    if state["ttft"] is None:
                        state["ttft"] = round(max(0.0, now_chunk - start), 3)
                elif typ == "response.completed":
                    state["completed"] = True
                stream_error = _native_stream_error(chunk)
                if stream_error:
                    state["status"] = "error"
                    state["error"] = stream_error
                if typ:
                    yield f"event: {typ}\ndata: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                else:
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            # SSETransport 已消费上游 [DONE]，Responses 客户端仍需要标准终止哨兵。
            yield "data: [DONE]\n\n"
        except UpstreamHTTPError as exc:
            state["status"] = "error"
            state["error"] = f"Responses 上游 HTTP {exc.status}: {exc.body[:500]}"
            err = {"type": "error", "error": {"message": state["error"]}}
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            state["status"] = "error"
            state["error"] = f"Responses 上游流式请求失败：{exc}"
            err = {"type": "error", "error": {"message": state["error"]}}
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"
        finally:
            active_config = executor.current_config or active_config
            active_provider_name = executor.current_provider_name or active_provider_name
            result = accumulator.result
            stream_dur = None
            if state["t_first_chunk"] is not None and state["t_last_chunk"] is not None:
                stream_dur = round(max(0.0, state["t_last_chunk"] - state["t_first_chunk"]), 3)
            _native_log(
                rid=rid, data=data, config=active_config, provider_name=active_provider_name,
                preset=preset, upstream_url=_native_upstream_url(active_config),
                payload={**data, "model": active_config.get("model_name", data.get("model")), "stream": True},
                raw_events=result.raw_events, status=state["status"], error=state["error"],
                start=start, ttft=state["ttft"], response=result.response,
                text_parts=result.text_parts, reasoning_parts=result.reasoning_parts,
                tool_calls=result.tool_calls, generation_id=result.generation_id,
                lifecycle=lifecycle,
                health_marked=False,
                chunks_count=state["chunks_count"],
                stream_duration=stream_dur,
            )

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-Id": rid,
    })


def _native_upstream_url(config: dict) -> str:
    resolved = resolve_channel(config)
    base = (resolved.get("base_url") or "").rstrip("/")
    path = resolved.get("path") or "/responses"
    return f"{base}/{path.lstrip('/')}"


def _strip_item_references(data: dict) -> dict:
    """去除跨请求 `item_reference`（无状态续聊下引用无意义）。

    zcode 等客户端会把上一轮 assistant 的 reasoning item 以 `item_reference`
    引用回传。网关本身无状态（各请求独立，无 previous_response_id 透传），
    任何无状态上游（如 Kimi coding 端点）都无法解析跨请求引用 → 400。
    引用目标（function_call/function_call_output 等）已作为具体 item 携带，
    剥离 item_reference 不丢失语义；引用内容（reasoning 文本）本就无法由
    Chat/无状态 Responses 表达，丢弃不改变输出。
    """
    if not isinstance(data, dict):
        return data
    raw_input = data.get("input")
    if not isinstance(raw_input, list) or data.get("previous_response_id"):
        return data
    if not any(
        isinstance(item, dict) and item.get("type") == "item_reference"
        for item in raw_input
    ):
        return data
    result = dict(data)
    result["input"] = [
        item for item in raw_input
        if not (isinstance(item, dict) and item.get("type") == "item_reference")
    ]
    return result


async def openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    try:
        data = json.loads(await request.body())
    except (TypeError, ValueError) as exc:
        return Response(f"无效的 JSON 请求：{exc}", status_code=400,
                        media_type="text/plain; charset=utf-8")
    data = _strip_item_references(data)
    auth = request.headers.get("Authorization", "")
    try:
        _cc, provider, config, provider_name, preset = _route_response(data, auth)
    except ResponseConversionError as exc:
        return Response(str(exc), status_code=422, media_type="text/plain; charset=utf-8")
    except ValueError as exc:
        if "授权" in str(exc) or "密钥" in str(exc):
            return Response(str(exc), status_code=401, media_type="text/plain; charset=utf-8")
        raise
    if provider_name == "openai-responses" and isinstance(provider, OpenAIResponsesProtocol):
        create_provider = getattr(_cc, "_create_provider", None)
        affinity_key = getattr(_cc, "_affinity_key", None)
        if data.get("stream", False):
            return await _native_stream(
                request, data, provider, config, provider_name, preset,
                create_provider=create_provider, affinity_key=affinity_key,
            )
        return await _native_nonstream(
            request, data, provider, config, provider_name, preset,
            create_provider=create_provider, affinity_key=affinity_key,
        )
    return await _compat_openai_responses(request, data)


async def _compat_openai_responses(request, data: dict | None = None):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    if data is None:
        body = await request.body()
        data = json.loads(body)
    auth = request.headers.get("Authorization", "")

    encoded = _encode_responses_for_chat(data)
    oai_body = dict(encoded.body)
    model = data.get("model", "flash")
    stream = data.get("stream", False)
    oai_body["model"] = model
    oai_body["stream"] = stream
    oai_body.setdefault("max_tokens", 8192)

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = stream
    cc._routing_protocol = "openai-chat-completions"
    cc._client_surface = "responses-compat"
    cc._requested_protocol = "openai-responses"
    cc._conversion_mode = "responses-to-chat"
    cc._conversion_loss = [
        diagnostic.code
        for diagnostic in encoded.diagnostics
        if diagnostic.severity in {"warning", "error"}
    ]
    result = await cc.process()
    if not stream:
        return _nonstream(result, data)
    return _stream(result)


def _convert_input(items):
    request = responses_to_request({"model": "", "input": items})
    return request_to_chat(request).body["messages"]


def _nonstream(resp, orig_data):
    oai = json.loads(resp.body)
    out = chat_response_to_responses(oai, orig_data.get("model", "unknown"))
    return Response(json.dumps(out, ensure_ascii=False), media_type="application/json; charset=utf-8")


def _stream(resp):
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    reasoning_id = f"rs_{uuid.uuid4().hex[:12]}"

    async def gen():
        nonlocal resp_id, msg_id, reasoning_id
        tool_calls: dict = {}  # key = tool_call index（OpenAI 流式规范：后续分片只带 index）
        text_parts = []
        reasoning_parts = []
        reasoning_started = False
        final_usage = {}
        yield f"event: response.created\ndata: {json.dumps({'type': 'response.created','response': {'id': resp_id,'object': 'response'}})}\n\n"
        yield f"event: response.in_progress\ndata: {json.dumps({'type': 'response.in_progress','response': {'id': resp_id}})}\n\n"
        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': 0,'item': {'id': msg_id,'type': 'message','role': 'assistant','content': []}})}\n\n"
        yield f"event: response.content_part.added\ndata: {json.dumps({'type': 'response.content_part.added','output_index': 0,'content_index': 0,'part': {'type': 'output_text'}})}\n\n"

        async for raw in resp.body_iterator:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                response_usage = {
                    "input_tokens": final_usage.get("prompt_tokens", 0),
                    "output_tokens": final_usage.get("completion_tokens", 0),
                    "total_tokens": final_usage.get("prompt_tokens", 0) + final_usage.get("completion_tokens", 0),
                    "input_tokens_details": {"cached_tokens": final_usage.get("cache_read_tokens", 0)},
                }
                output = []
                text = "".join(text_parts)
                if text:
                    output.append({"type": "message", "id": msg_id, "role": "assistant",
                                   "content": [{"type": "output_text", "text": text}]})
                if reasoning_started:
                    reasoning_text = "".join(reasoning_parts)
                    reasoning_item = {"type": "reasoning", "id": reasoning_id,
                                      "summary": [{"type": "summary_text", "text": reasoning_text}],
                                      "status": "completed"}
                    output.append(reasoning_item)
                    yield f"event: response.reasoning_summary_text.done\ndata: {json.dumps({'type': 'response.reasoning_summary_text.done','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'text': reasoning_text})}\n\n"
                    yield f"event: response.reasoning_summary_part.done\ndata: {json.dumps({'type': 'response.reasoning_summary_part.done','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'part': {'type': 'summary_text','text': reasoning_text}})}\n\n"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': 1,'item': reasoning_item})}\n\n"
                output.extend({k: v for k, v in item.items() if not k.startswith("_")}
                              for item in tool_calls.values())
                yield f"event: response.output_text.done\ndata: {json.dumps({'type': 'response.output_text.done','output_index': 0,'content_index': 0,'item_id': msg_id,'text': text})}\n\n"
                yield f"event: response.content_part.done\ndata: {json.dumps({'type': 'response.content_part.done','output_index': 0,'content_index': 0,'part': {'type': 'output_text','text': text}})}\n\n"
                if text:
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': 0,'item': output[0]})}\n\n"
                for output_index, item in enumerate(tool_calls.values(), start=2 if reasoning_started else 1):
                    clean = {k: v for k, v in item.items() if not k.startswith("_")}
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': output_index,'item': clean})}\n\n"
                yield f"event: response.completed\ndata: {json.dumps({'type': 'response.completed','response': {'id': resp_id, 'usage': response_usage, 'output': output}})}\n\n"
                return
            try:
                delta = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = delta.get("choices", [])
            if not choices:
                continue
            if delta.get("usage"):
                final_usage = delta["usage"]
            d = choices[0].get("delta", {})
            reasoning = d.get("reasoning_content") or d.get("reasoning") or ""
            if reasoning:
                if not reasoning_started:
                    reasoning_started = True
                    yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': 1,'item': {'id': reasoning_id,'type': 'reasoning','summary': [],'status': 'in_progress'}})}\n\n"
                    yield f"event: response.reasoning_summary_part.added\ndata: {json.dumps({'type': 'response.reasoning_summary_part.added','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'part': {'type': 'summary_text'}})}\n\n"
                reasoning = str(reasoning)
                reasoning_parts.append(reasoning)
                yield f"event: response.reasoning_summary_text.delta\ndata: {json.dumps({'type': 'response.reasoning_summary_text.delta','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'delta': reasoning})}\n\n"
            content = d.get("content", "")
            if content:
                text_parts.append(content)
                yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta','output_index': 0,'content_index': 0,'item_id': msg_id,'delta': content})}\n\n"

            tc = d.get("tool_calls")
            if tc:
                for t in tc:
                    # OpenAI 流式规范：首个分片带 id/name，后续仅带 index + arguments 分片。
                    # 必须按 index 聚合；按 id 聚合会因后续分片无 id 而给每个参数分片新建
                    # function_call（2026-09-14 实测致 Codex 历史碎裂 → DeepSeek "No tool output"）。
                    idx = t.get("index", 0)
                    fn = t.get("function") or {}
                    item = tool_calls.get(idx)
                    if item is None:
                        real_id = t.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                        item = {'type': 'function_call', 'id': real_id, 'call_id': real_id,
                                'name': fn.get('name', '') or '', 'arguments': '',
                                '_synth_id': not bool(t.get("id"))}
                        tool_calls[idx] = item
                        tool_output_index = idx + (2 if reasoning_started else 1)
                        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': tool_output_index,'item': {'type': 'function_call','id': real_id,'call_id': real_id,'name': item['name']}})}\n\n"
                    else:
                        # 极少数上游首个分片不带 id：后续补到时替换合成 id（保持稳定聚合）
                        if t.get("id") and item.get("_synth_id"):
                            item['id'] = item['call_id'] = t["id"]
                            item['_synth_id'] = False
                        if fn.get('name') and not item['name']:
                            item['name'] = fn['name']
                    args = fn.get("arguments", "")
                    if args:
                        item["arguments"] += args
                        tool_output_index = idx + (2 if reasoning_started else 1)
                        yield f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta','item_id': item['id'],'output_index': tool_output_index,'delta': args})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
