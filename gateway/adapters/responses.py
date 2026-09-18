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
from ..observability import RequestContext, record_metric
from ..providers.base import stream_log
from ..providers.channel import resolve_channel
from ..providers.openai_responses import (
    OpenAIResponsesProtocol,
    UpstreamHTTPError,
    _attach_pricing,
    usage_from_responses,
)
from ..settings import resolve_leaf_model
from ..upstream_health import mark_failure as up_mark_failure
from ..upstream_health import mark_success as up_mark_success

logger = logging.getLogger(__name__)


def _response_tools_to_chat(tools):
    """仅为路由探测把 Responses tools 转成内部 Chat 工具形态。

    该转换只用于选择叶子上游；真正发送到 Responses 上游时仍使用原始
    `tools` 字段，不会经过此兼容表示。
    """
    out = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") != "function" or "function" in tool:
            out.append(dict(tool))
            continue
        fn = {k: tool[k] for k in ("name", "description", "parameters", "strict") if k in tool}
        out.append({"type": "function", "function": fn})
    return out


def _route_response(data: dict, auth: str):
    """复用现有模型路由，但不改变原始 Responses 请求。"""
    input_data = data.get("input")
    if input_data is None or input_data == [] or input_data == "":
        input_data = data.get("prompt")
    if input_data is None:
        input_data = data.get("conversation")
    if isinstance(input_data, str):
        messages = [{"role": "user", "content": input_data}]
    elif isinstance(input_data, list):
        messages = _convert_input(input_data)
    elif input_data is None:
        messages = []
    else:
        messages = [{"role": "user", "content": str(input_data)}]
    instructions = data.get("instructions", "")
    if instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    model = data.get("model", "flash")
    route_body = {
        "model": model,
        "messages": messages,
        "tools": _response_tools_to_chat(data.get("tools")),
        "tool_choice": data.get("tool_choice", "auto"),
        "stream": bool(data.get("stream", False)),
    }
    if "max_output_tokens" in data:
        route_body["max_tokens"] = data["max_output_tokens"]
    for key in ("temperature", "reasoning", "session_id", "user_id"):
        if key in data:
            route_body[key] = data[key]
    cc = ChatCompletions.from_body(route_body, auth)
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


async def _collect_stream_as_response(provider, config: dict, data: dict):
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
    async for chunk in provider.raw_stream(config, data):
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
                generation_id: str = "") -> None:
    usage = _native_usage(response, config)
    elapsed = round(max(0.0, time.time() - start), 3)
    content, reasoning, calls = _response_summary(response, text_parts, reasoning_parts, tool_calls)
    channel = str(config.get("channel") or "")
    leaf = resolve_leaf_model(data.get("model", ""), config.get("_leaf_model", ""))
    if channel:
        if status == "ok":
            up_mark_success(channel)
        else:
            up_mark_failure(channel, error or "")
    record_metric(RequestContext(
        request_id=rid, model=data.get("model", ""), leaf_model=leaf,
        channel=channel, protocol=provider_name, ttft=ttft, elapsed=elapsed,
        usage=usage, status=status, error=error, generation_id=generation_id,
    ))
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
    )
    stream_log(
        "openai-responses-native", config, config.get("model_name", ""),
        upstream_url, payload, status_code=200 if status == "ok" else 500,
        raw_events=raw_events, error_message=error,
    )


async def _native_nonstream(request, data, provider, config, provider_name, preset):
    rid = gen_request_id()
    config = resolve_channel(dict(config))
    config["_request_id"] = rid
    start = time.time()
    if config.get("oauth_provider"):
        try:
            (response, raw_events, text_parts, reasoning_parts,
             tool_calls, generation_id, error) = await _collect_stream_as_response(
                provider, config, data)
        except Exception as exc:  # noqa: BLE001
            response, raw_events, text_parts, reasoning_parts, tool_calls = {}, [], [], [], []
            generation_id, error = "", f"Responses 上游请求失败：{exc}"
        _native_log(rid=rid, data=data, config=config, provider_name=provider_name,
                    preset=preset, upstream_url=_native_upstream_url(config),
                    payload={**data, "model": config.get("model_name", data.get("model")),
                             "stream": True}, raw_events=raw_events,
                    status="error" if error else "ok", error=error, start=start,
                    ttft=None, response=response, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, tool_calls=tool_calls,
                    generation_id=generation_id)
        if error:
            return Response(error, status_code=502,
                            media_type="text/plain; charset=utf-8",
                            headers={"X-Request-Id": rid})
        return Response(json.dumps(response, ensure_ascii=False),
                        media_type="application/json; charset=utf-8",
                        headers={"X-Request-Id": rid})
    try:
        status, headers, content, payload, upstream_url = await provider.raw_call(config, data)
    except Exception as exc:  # noqa: BLE001
        error = f"Responses 上游请求失败：{exc}"
        _native_log(rid=rid, data=data, config=config, provider_name=provider_name,
                    preset=preset, upstream_url="", payload=data, raw_events=[],
                    status="error", error=error, start=start, ttft=None, response={},
                    text_parts=[], reasoning_parts=[], tool_calls=[])
        return Response(error, status_code=502, media_type="text/plain; charset=utf-8",
                        headers={"X-Request-Id": rid})

    try:
        response = json.loads(content)
    except (TypeError, ValueError):
        response = {}
    error = ""
    if status >= 400:
        error = f"Responses 上游 HTTP {status}"
    _native_log(rid=rid, data=data, config=config, provider_name=provider_name,
                preset=preset, upstream_url=upstream_url, payload=payload,
                raw_events=[response] if response else [], status="error" if error else "ok",
                error=error, start=start, ttft=None, response=response,
                text_parts=[], reasoning_parts=[], tool_calls=[],
                generation_id=str(response.get("id") or ""))
    response_headers = {"X-Request-Id": rid}
    content_type = headers.get("content-type")
    if content_type:
        response_headers["Content-Type"] = content_type
    return Response(content, status_code=status, headers=response_headers)


async def _native_stream(request, data, provider, config, provider_name, preset):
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

    async def generate():
        nonlocal response, generation_id
        try:
            async for chunk in provider.raw_stream(config, data):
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
            _native_log(
                rid=rid, data=data, config=config, provider_name=provider_name,
                preset=preset, upstream_url=_native_upstream_url(config),
                payload={**data, "model": config.get("model_name", data.get("model")), "stream": True},
                raw_events=raw_events, status=state["status"], error=state["error"],
                start=start, ttft=state["ttft"], response=response,
                text_parts=text_parts, reasoning_parts=reasoning_parts,
                tool_calls=tool_calls, generation_id=generation_id,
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
    except ValueError as exc:
        if "授权" in str(exc) or "密钥" in str(exc):
            return Response(str(exc), status_code=401, media_type="text/plain; charset=utf-8")
        raise
    if provider_name == "openai-responses" and isinstance(provider, OpenAIResponsesProtocol):
        if data.get("stream", False):
            return await _native_stream(request, data, provider, config, provider_name, preset)
        return await _native_nonstream(request, data, provider, config, provider_name, preset)
    return await _compat_openai_responses(request)


async def _compat_openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    auth = request.headers.get("Authorization", "")

    input_data = data.get("input")
    if input_data is None or input_data == [] or input_data == "":
        input_data = data.get("prompt")
    if input_data is None:
        input_data = data.get("conversation")
    if isinstance(input_data, str):
        messages = [{"role": "user", "content": input_data}]
    elif isinstance(input_data, list):
        messages = _convert_input(input_data)
    elif input_data is None:
        messages = []
    else:
        messages = [{"role": "user", "content": str(input_data)}]

    instructions = data.get("instructions", "")
    if instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    model = data.get("model", "flash")
    stream = data.get("stream", False)
    oai_body = {"model": model, "messages": messages, "stream": stream,
                "max_tokens": data.get("max_output_tokens", 8192)}
    for k in ("temperature", "tool_choice"):
        if k in data:
            oai_body[k] = data[k]
    tools = data.get("tools", [])
    if tools:
        filtered = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") in ("function", "code_interpreter", "file_search", "web_search"):
                if t["type"] == "function":
                    fn = dict(t.get("function", {}))
                    if "name" not in fn and "name" in t:
                        fn["name"] = t["name"]
                    if "description" not in fn and "description" in t:
                        fn["description"] = t["description"]
                    if "parameters" not in fn and "parameters" in t:
                        fn["parameters"] = t["parameters"]
                    filtered.append({"type": "function", "function": fn})
                else:
                    filtered.append(t)
        if filtered:
            oai_body["tools"] = filtered

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = stream
    result = await cc.process()
    if not stream:
        return _nonstream(result, data)
    return _stream(result)


def _convert_input(items):
    messages = []
    for item in items:
        if isinstance(item, dict):
            typ = item.get("type", "message")
            role = item.get("role", "assistant" if typ == "function_call" else "user")
            content = item.get("content", "")
            if typ == "function_call":
                fn_name = item.get("name", "")
                fn_args = item.get("arguments", "{}")
                messages.append({"role": "assistant", "content": "",
                                 "tool_calls": [{"id": item.get("call_id", f"call_{uuid.uuid4().hex[:12]}"),
                                                 "type": "function",
                                                 "function": {"name": fn_name, "arguments": fn_args}}]})
            elif typ == "function_call_output":
                # Responses API 的工具结果字段是 `output`（字符串或内容块数组），不是 `content`。
                # 此前误读 content 会把工具结果转成空 tool 消息，上游模型便「看不到工具调用结果」
                # （Codex /codex/responses 落到 chat 叶子走兼容面时命中，2026-09-14 修复）。
                out = item.get("output")
                if out is None:
                    out = item.get("content", "")
                if isinstance(out, list):
                    out = "\n".join(
                        str(p.get("text", "")) if isinstance(p, dict) else str(p)
                        for p in out
                    )
                messages.append({"role": "tool", "content": str(out) if out is not None else "",
                                 "tool_call_id": item.get("call_id", "")})
            elif isinstance(content, list):
                texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "input_text"]
                messages.append({"role": role, "content": "\n".join(texts)})
            else:
                messages.append({"role": role, "content": str(content) if content else ""})
        else:
            messages.append({"role": "user", "content": str(item)})
    return messages


def _nonstream(resp, orig_data):
    oai = json.loads(resp.body)
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tc = msg.get("tool_calls")
    usage = oai.get("usage", {})
    rid = f"resp_{uuid.uuid4().hex[:12]}"
    response_usage = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
        "input_tokens_details": {"cached_tokens": usage.get("cache_read_tokens", 0)},
    }
    if usage.get("completion_tokens_details"):
        response_usage["output_tokens_details"] = usage["completion_tokens_details"]
    if usage.get("cost_details"):
        response_usage["cost_details"] = usage["cost_details"]
    out = {"id": rid, "object": "response", "created": int(time.time()),
           "model": orig_data.get("model", "unknown"), "usage": response_usage}
    output = []
    if reasoning:
        output.append({"type": "reasoning", "id": f"rs_{uuid.uuid4().hex[:12]}",
                       "summary": [{"type": "summary_text", "text": str(reasoning)}]})
    if content:
        output.append({"type": "message", "id": f"msg_{uuid.uuid4().hex[:12]}", "role": "assistant",
                        "content": [{"type": "output_text", "text": content}]})
    if tc:
        for t in tc:
            fn = t.get("function", {})
            output.append({"type": "function_call", "id": t.get("id", ""), "call_id": t.get("id", ""),
                           "name": fn.get("name", ""), "arguments": fn.get("arguments", "{}")})
    out["output"] = output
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
