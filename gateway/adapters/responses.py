"""OpenAI Responses API 代理 — 完整 SSE 协议"""

from __future__ import annotations
import json
import logging
import time
import uuid
from starlette.responses import Response, StreamingResponse
from ..chat import ChatCompletions
from ..logging.completions import write_async as write_chat_log_mongo
from ..logging.usage import gen_request_id, write_async as write_usage_log
from ..observability import RequestContext, RequestLifecycle, record_metric
from ..ir import (
    chat_response_to_responses,
    request_to_chat,
    responses_to_request,
    responses_tools_to_chat,
)
from ..providers.base import stream_log
from ..providers.channel import resolve_channel
from ..providers.openai_responses import (
    OpenAIResponsesProtocol,
    UpstreamHTTPError,
    _attach_pricing,
    usage_from_responses,
)
from ..request_executor import RequestExecutor
from ..settings import resolve_leaf_model
from ..upstream_health import mark_failure as up_mark_failure
from ..upstream_health import mark_success as up_mark_success

logger = logging.getLogger(__name__)


class ResponseConversionError(ValueError):
    """Responses 兼容转换无法安全完成。"""


def _encode_responses_for_chat(data: dict):
    """统一完成 Responses → Canonical IR → Chat 的请求编码。"""
    encoded = request_to_chat(responses_to_request(data))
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
    """复用现有模型路由，但不改变原始 Responses 请求。"""
    route_body = _encode_responses_for_chat(data).body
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


def _response_summary(response: dict, text_parts: list[str], reasoning_parts: list[str], tool_calls: list[dict]):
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
                "function": {"name": item.get("name", ""),
                              "arguments": item.get("arguments", "")},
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
    raw_events = []
    response = {}
    text_parts = []
    reasoning_parts = []
    tool_calls = []
    generation_id = ""
    error = ""
    async for chunk in chunks:
        raw_events.append(chunk)
        typ = str(chunk.get("type") or "")
        if not generation_id:
            generation_id = str((chunk.get("response") or {}).get("id") or chunk.get("id") or "")
        if typ == "response.output_text.delta":
            text_parts.append(str(chunk.get("delta") or ""))
        elif typ in {"response.reasoning_summary_text.delta", "response.reasoning.delta",
                     "response.reasoning_text.delta"}:
            reasoning_parts.append(str(chunk.get("delta") or ""))
        elif typ == "response.output_item.added":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                tool_calls.append({
                    "id": item.get("id", ""), "call_id": item.get("call_id", ""),
                    "type": "function", "function": {
                        "name": item.get("name", ""), "arguments": ""},
                })
        elif typ == "response.function_call_arguments.delta" and tool_calls:
            tool_calls[-1]["function"]["arguments"] += str(chunk.get("delta") or "")
        elif typ in ("response.completed", "response.incomplete"):
            # response.incomplete 是「生成提前停止」的正常终态（常见 max_output_tokens 截断），
            # 不是错误；照常收下 response 对象，保留已产出的内容与用量。
            response = dict(chunk.get("response") or {})
        elif typ == "error" or typ.endswith((".error", ".failed", ".cancelled")):
            error = str((chunk.get("error") or {}).get("message") or "Responses 上游返回失败")
    if not response:
        return {}, raw_events, text_parts, reasoning_parts, tool_calls, generation_id, error or "上游未返回 response.completed"
    # Codex backend 的 response.completed 在部分版本中 output=[]，但前面的
    # output_text/tool-call 事件仍是完整的；为非流式客户端补齐标准 output。
    if not response.get("output"):
        output = []
        text = "".join(text_parts)
        if text:
            output.append({"type": "message", "role": "assistant",
                           "status": "completed", "content": [
                               {"type": "output_text", "text": text}]})
        for call in tool_calls:
            fn = call.get("function") or {}
            output.append({"type": "function_call", "id": call.get("id", ""),
                           "call_id": call.get("call_id", ""),
                           "name": fn.get("name", ""),
                           "arguments": fn.get("arguments", "")})
        response["output"] = output
    return response, raw_events, text_parts, reasoning_parts, tool_calls, generation_id, error


def _native_log(*, rid: str, data: dict, config: dict, provider_name: str, preset: str,
                upstream_url: str, payload: dict, raw_events: list, status: str,
                error: str, start: float, ttft: float | None, response: dict,
                text_parts: list[str], reasoning_parts: list[str], tool_calls: list[dict],
                generation_id: str = "", lifecycle: RequestLifecycle | None = None,
                health_marked: bool = True) -> None:
    usage = _native_usage(response, config)
    elapsed = round(max(0.0, time.time() - start), 3)
    content, reasoning, calls = _response_summary(response, text_parts, reasoning_parts, tool_calls)
    channel = str(config.get("channel") or "")
    leaf = resolve_leaf_model(data.get("model", ""), config.get("_leaf_model", ""))
    if channel and health_marked:
        if status == "ok":
            up_mark_success(channel)
        else:
            up_mark_failure(channel, error or "")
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
    # MySQL 用量落库：/codex/responses 面此前只写 MongoDB，导致
    # llm_usage_logs 完全没有该面记录（日志详情页「用量与成本」读 MySQL → 显示无用量）。
    # 口径与 chat.py::_after_generation 保持一致：cost_prompt = 未命中输入 + 缓存命中。
    if usage and usage.get("prompt_tokens") is not None:
        try:
            cb = usage.get("cost_breakdown") or {}
            comp_tok = usage.get("completion_tokens", 0) or 0
            cpu = cb.get("input_usd", 0) + cb.get("cache_read_usd", 0)
            it = (usage.get("completion_tokens_details") or {}).get("image_tokens", 0) or 0
            write_usage_log(
                model_name=data.get("model", ""), prompt_tokens=usage["prompt_tokens"],
                completion_tokens=comp_tok, ttft=ttft, elapsed_time=elapsed,
                tps=None, cost_usd=cb.get("total_usd", 0),
                cost_prompt_usd=cpu, cost_completion_usd=cb.get("completion_usd", 0),
                request_id=rid, cache_read_tokens=usage.get("cache_read_tokens", 0),
                log_type="image_generation" if it > 0 else "",
                leaf_model=leaf, status=status if status in ("ok", "error") else "ok",
            )
        except Exception as _e:  # noqa: BLE001
            logger.warning("native usage_log.write failed: %s", _e)

    write_chat_log_mongo(
        request_id=rid, model=data.get("model", ""), request_body=data,
        response_content=content, response_reasoning=reasoning,
        response_usage=usage, response_tool_calls=calls, response_images=[],
        elapsed=elapsed, ttft=ttft, status=status, provider=provider_name,
        preset=preset, generation_id=generation_id or None, leaf_model=leaf,
        error_message=error or None,
        requested_protocol=lifecycle.ctx.requested_protocol,
        leaf_protocol=lifecycle.ctx.leaf_protocol,
        conversion_mode=lifecycle.ctx.conversion_mode,
        conversion_loss=lifecycle.ctx.conversion_loss,
    )
    stream_log(
        "openai-responses-native", config, config.get("model_name", ""),
        upstream_url, payload, status_code=200 if status == "ok" else 500,
        raw_events=raw_events, error_message=error,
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
    raw_events: list[dict] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict] = []
    response: dict = {}
    generation_id = ""
    state = {"status": "ok", "error": "", "ttft": None, "completed": False}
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
        nonlocal response, generation_id, active_config, active_provider_name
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
                raw_events.append(chunk)
                typ = str(chunk.get("type") or "")
                if not generation_id:
                    generation_id = str((chunk.get("response") or {}).get("id") or chunk.get("id") or "")
                if state["ttft"] is None and typ in {
                    "response.output_text.delta", "response.reasoning_summary_text.delta",
                    "response.reasoning.delta", "response.function_call_arguments.delta",
                }:
                    state["ttft"] = round(max(0.0, time.time() - start), 3)
                if typ == "response.output_text.delta":
                    text_parts.append(str(chunk.get("delta") or ""))
                elif typ in {"response.reasoning_summary_text.delta", "response.reasoning.delta",
                             "response.reasoning_text.delta"}:
                    reasoning_parts.append(str(chunk.get("delta") or ""))
                elif typ == "response.function_call_arguments.delta" and tool_calls:
                    tool_calls[-1]["function"]["arguments"] += str(chunk.get("delta") or "")
                elif typ == "response.output_item.added":
                    item = chunk.get("item") or {}
                    if item.get("type") == "function_call":
                        tool_calls.append({
                            "id": item.get("id", ""), "call_id": item.get("call_id", ""),
                            "type": "function", "function": {
                                "name": item.get("name", ""), "arguments": ""},
                        })
                elif typ == "response.completed":
                    response = chunk.get("response") or {}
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
            _native_log(
                rid=rid, data=data, config=active_config, provider_name=active_provider_name,
                preset=preset, upstream_url=_native_upstream_url(active_config),
                payload={**data, "model": active_config.get("model_name", data.get("model")), "stream": True},
                raw_events=raw_events, status=state["status"], error=state["error"],
                start=start, ttft=state["ttft"], response=response,
                text_parts=text_parts, reasoning_parts=reasoning_parts,
                tool_calls=tool_calls, generation_id=generation_id, lifecycle=lifecycle,
                health_marked=False,
            )

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-Id": rid,
    })


def _native_upstream_url(config: dict) -> str:
    resolved = resolve_channel(config)
    base = (resolved.get("base_url") or "").rstrip("/")
    path = resolved.get("path") or "/responses"
    return f"{base}/{path.lstrip('/')}"


async def openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    try:
        data = json.loads(await request.body())
    except (TypeError, ValueError) as exc:
        return Response(f"无效的 JSON 请求：{exc}", status_code=400,
                        media_type="text/plain; charset=utf-8")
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
    return await _compat_openai_responses(request)


async def _compat_openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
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
