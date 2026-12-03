"""OpenAI Responses API 代理 — 完整 SSE 协议"""

from __future__ import annotations
import json
import logging
import re
import time
from starlette.responses import JSONResponse, Response, StreamingResponse
from ..chat import ChatCompletions, FailoverError
from ..logging.usage import gen_request_id
from ..observability import RequestContext, RequestLifecycle
from ..ir import (
    request_to_chat,
    responses_to_request,
    responses_tools_to_chat,
)
from ..providers.channel import resolve_channel
from ..settings import CODEX_MODEL_SLUGS, MODEL_CONFIGS, resolve_alias
from ..providers.openai_responses import (
    OpenAIResponsesProtocol,
    UpstreamHTTPError,
)
from ..providers.responses_facade import as_responses_provider
from ..request_executor import RequestExecutor
from ..responses_compat import encode_nonstream_response, encode_stream_response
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


def _route_response(data: dict, auth: str, session: str | None = None):
    """复用现有模型路由，但不改变原始 Responses 请求。

    路由探测只关心「模型名 → 叶子」选择；native Responses 叶子（kimi/ds/codex 等）
    的请求会原样透传，不需要 Chat 表达，故此处用宽松转换（strict=False）——
    item_reference 等原生续聊 item 跳过即可，不应阻塞路由。

    ``session`` 是 WS 增量续聊键（PROP-082）：Codex 客户端按会话带 `session-id`，
    同一键的连续请求复用上游 WS 连接与 previous_response_id。
    """
    route_body = _encode_responses_for_chat(data, strict=False).body
    messages = route_body["messages"]
    route_body["stream"] = bool(data.get("stream", False))
    for key in ("temperature", "reasoning", "session_id", "user_id"):
        if key in data:
            route_body[key] = data[key]
    cc = ChatCompletions.from_body(route_body, auth)
    if session:
        cc.jchat_session_id = session
    # 通常优先用 Responses 上游；个别叶子可声明 Responses 客户端应通过
    # Chat→Responses 兼容层接入，避免原生 Responses 返回客户端未展示的事件变体。
    resolved_model = resolve_alias(str(data.get("model") or ""))
    model_config = MODEL_CONFIGS.get(resolved_model) or {}
    cc._routing_protocol = model_config.get("_responses_protocol") or "openai-responses"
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


def _status_from_error(message: str, default: int = 502) -> int:
    """从上游错误文本中尽量提取 HTTP 状态；429 等应回传给客户端。"""
    match = re.search(r"\((\d{3})\)", message or "") or re.search(
        r"HTTP\s+(\d{3})", message or "", re.IGNORECASE
    )
    if match:
        status = int(match.group(1))
        if 400 <= status <= 599:
            return status
    return default


def _request_id_error(request_id: str, message: str, status: int | None = None) -> JSONResponse:
    """错误响应同时带 request_id 到 body/header；message 末尾也放一份供只读文本的客户端。"""
    status = status or _status_from_error(message)
    display_message = f"{message} [request_id={request_id}]"
    return JSONResponse(
        {
            "error": {
                "message": display_message,
                "type": "upstream_error",
            },
            "request_id": request_id,
        },
        status_code=status,
        headers={"X-Request-Id": request_id},
    )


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
                # 能力外观：chat/gemini 叶子没有 raw_stream，这里按尝试包装，
                # failover 到任意候选都无需执行器/路由感知协议差异
                facade = as_responses_provider(current_provider)
                async for chunk in facade.raw_stream(current_config, data):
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
            return _request_id_error(rid, error)
        return Response(json.dumps(response, ensure_ascii=False),
                        media_type="application/json; charset=utf-8",
                        headers={"X-Request-Id": rid})
    try:
        result = await executor.execute_call(
            lambda current_provider, current_config: as_responses_provider(
                current_provider
            ).raw_call(current_config, data),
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
        return _request_id_error(rid, error)

    try:
        response = json.loads(content)
    except (TypeError, ValueError):
        response = {}
    error = ""
    if status >= 400:
        error = f"Responses 上游 HTTP {status}"
        if isinstance(response, dict):
            response.setdefault("request_id", rid)
            if isinstance(response.get("error"), dict):
                response["error"].setdefault("request_id", rid)
            content = json.dumps(response, ensure_ascii=False)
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
                # 能力外观：chat/gemini 叶子没有 raw_stream，这里按尝试包装，
                # failover 到任意候选都无需执行器/路由感知协议差异
                facade = as_responses_provider(current_provider)
                async for chunk in facade.raw_stream(current_config, data):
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
            err = {
                "type": "error",
                "error": {"message": f"{state['error']} [request_id={rid}]"},
                "request_id": rid,
            }
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            state["status"] = "error"
            state["error"] = f"Responses 上游流式请求失败：{exc}"
            err = {
                "type": "error",
                "error": {"message": f"{state['error']} [request_id={rid}]"},
                "request_id": rid,
            }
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


def _is_codex_surface(request) -> bool:
    """请求是否来自 `/codex` 网关原生 Codex 面。"""
    path = getattr(getattr(request, "url", None), "path", "") or ""
    return path.startswith("/codex")


def _codex_whitelist_error(model: str) -> str | None:
    """非白名单模型经 /codex/* 进入时的显式拒绝原因（None = 放行）。

    背景：`/codex/responses` 复用 `openai_responses`，不校验白名单，未注册模型名会经
    `ModelRouter._route_fallback` 静默落到 OpenRouter→OpenAI 官方（另一条计费路径），
    既不报错也难以察觉。此处改成显式 400，消除静默兜底。
    """
    if not model:
        return None
    if model in CODEX_MODEL_SLUGS:
        return None
    # 别名链解析后再判一次，兼容 main/dsf 这类等价名
    if resolve_alias(model) in CODEX_MODEL_SLUGS:
        return None
    return (
        f"模型 `{model}` 不在 /codex 面的白名单内（CODEX_MODEL_SLUGS）。"
        f"可用模型见 GET /codex/models。"
    )


async def openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    try:
        data = json.loads(await request.body())
    except (TypeError, ValueError) as exc:
        return Response(f"无效的 JSON 请求：{exc}", status_code=400,
                        media_type="text/plain; charset=utf-8")
    data = _strip_item_references(data)
    if _is_codex_surface(request):
        deny = _codex_whitelist_error(str(data.get("model") or ""))
        if deny:
            logger.warning("拒绝 /codex 非白名单模型: %s", data.get("model"))
            return Response(deny, status_code=400, media_type="text/plain; charset=utf-8")
    auth = request.headers.get("Authorization", "")
    # WS 增量续聊键（PROP-082）：Codex 客户端按会话发 `session-id` 头；body 的
    # session_id 只作为兼容回退，且必须从上游 payload 中剔除（ChatGPT codex
    # 后端会以 `Unsupported parameter: session_id` 拒绝）。
    session = (
        request.headers.get("session-id")
        or request.headers.get("x-session-id")
        or data.get("session_id")
    )
    if session:
        session = str(session).strip() or None
    data.pop("session_id", None)
    try:
        _cc, provider, config, provider_name, preset = _route_response(data, auth, session=session)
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
    return await _compat_openai_responses(request, data, session=session)


async def _compat_openai_responses(request, data: dict | None = None, session: str | None = None):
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
    if session and not cc.jchat_session_id:
        cc.jchat_session_id = session
    cc._routing_protocol = "openai-chat-completions"
    cc._client_surface = "responses-compat"
    cc._requested_protocol = "openai-responses"
    cc._conversion_mode = "responses-to-chat"
    cc._conversion_loss = [
        diagnostic.code
        for diagnostic in encoded.diagnostics
        if diagnostic.severity in {"warning", "error"}
    ]
    try:
        result = await cc.process()
    except FailoverError as exc:
        request_id = getattr(exc, "request_id", "") or ""
        status = _status_from_error(str(exc))
        message = str(exc)
        if request_id:
            message = f"{message} [request_id={request_id}]"
        body = {"error": {"message": message, "code": status}}
        headers = {}
        if request_id:
            body["request_id"] = request_id
            headers["X-Request-Id"] = request_id
        return JSONResponse(body, status_code=status, headers=headers)
    if not stream:
        return _nonstream(result, data)
    return _stream(result, model)


def _convert_input(items):
    request = responses_to_request({"model": "", "input": items})
    return request_to_chat(request).body["messages"]


def _copy_request_id(src, dst):
    request_id = (getattr(src, "headers", {}) or {}).get("X-Request-Id")
    if request_id:
        dst.headers["X-Request-Id"] = request_id
    return dst


def _nonstream(resp, orig_data):
    return _copy_request_id(resp, encode_nonstream_response(resp, orig_data))


def _stream(resp, model: str = "unknown"):
    return _copy_request_id(resp, encode_stream_response(resp, model))
