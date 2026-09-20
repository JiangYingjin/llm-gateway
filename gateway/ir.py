from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
import json
import time
import uuid


@dataclass(frozen=True, slots=True)
class CanonicalItem:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    @property
    def identity(self) -> str:
        return str(self.data.get("id") or self.data.get("call_id") or "")


@dataclass(frozen=True, slots=True)
class CanonicalRequest:
    model: str
    input_items: tuple[CanonicalItem, ...] = ()
    instructions: str = ""
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: Any = "auto"
    options: dict[str, Any] = field(default_factory=dict)
    continuation: dict[str, Any] = field(default_factory=dict)
    extensions: dict[str, Any] = field(default_factory=dict)
    # 未被当前 IR 消费的顶层字段仍保留，便于同协议重新编码和审计。
    envelope: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ConversionDiagnostic:
    code: str
    message: str
    item_type: str = ""
    severity: str = "warning"


@dataclass(frozen=True, slots=True)
class EncodedRequest:
    body: dict[str, Any]
    diagnostics: tuple[ConversionDiagnostic, ...] = ()


def _copy_dict(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _select_responses_input(body: Mapping[str, Any]) -> Any:
    """按 Responses 兼容入口的历史优先级选择输入，不改写原始 body。"""
    value = body.get("input")
    if value is None or value == [] or value == "":
        value = body.get("prompt")
    if value is None:
        value = body.get("conversation")
    return value


def responses_tools_to_chat(tools: Any) -> list[dict[str, Any]]:
    """把 Responses function tool 变成 Chat function tool。

    非 function 工具保留原结构，交给具体 Chat 上游决定是否支持；这样不会在
    Canonical IR 层静默丢掉 provider-specific tool。
    """
    result: list[dict[str, Any]] = []
    for tool in tools or ():
        if not isinstance(tool, Mapping):
            continue
        item = dict(tool)
        if item.get("type") == "function" and "function" not in item:
            fn = {
                key: item[key]
                for key in ("name", "description", "parameters", "strict")
                if key in item
            }
            item = {"type": "function", "function": fn}
        result.append(item)
    return result


def responses_to_request(body: Mapping[str, Any]) -> CanonicalRequest:
    items: list[CanonicalItem] = []
    raw_input = _select_responses_input(body)
    if isinstance(raw_input, str):
        raw_input = [{"type": "message", "role": "user", "content": raw_input}]
    elif raw_input is None:
        raw_input = []
    elif not isinstance(raw_input, list):
        raw_input = [{"type": "message", "role": "user", "content": str(raw_input)}]
    for value in raw_input:
        if isinstance(value, Mapping):
            item = dict(value)
            item_type = str(item.get("type") or "message")
            if item_type == "input_text":
                item_type = "message"
                item = {"type": "message", "role": "user", "content": [item]}
            items.append(CanonicalItem(item_type, item, "responses"))
        else:
            items.append(CanonicalItem("message", {"role": "user", "content": str(value)}, "responses"))
    options = {
        key: body[key]
        for key in (
            "temperature", "max_output_tokens", "top_p", "stream",
            "parallel_tool_calls", "max_tool_calls",
        )
        if key in body
    }
    continuation = {key: body[key] for key in ("previous_response_id", "conversation") if key in body}
    extensions = {key: body[key] for key in ("metadata", "store", "include", "reasoning") if key in body}
    tools = tuple(_copy_dict(tool) for tool in body.get("tools") or () if isinstance(tool, Mapping))
    known = {
        "model", "input", "prompt", "conversation", "instructions", "tools", "tool_choice",
        *options, *continuation, *extensions,
    }
    return CanonicalRequest(
        model=str(body.get("model") or "flash"),
        input_items=tuple(items),
        instructions=str(body.get("instructions") or ""),
        tools=tools,
        tool_choice=body.get("tool_choice", "auto"),
        options=options,
        continuation=continuation,
        extensions=extensions,
        envelope={key: value for key, value in body.items() if key not in known},
    )


def chat_to_request(body: Mapping[str, Any]) -> CanonicalRequest:
    items: list[CanonicalItem] = []
    for message in body.get("messages") or ():
        if not isinstance(message, Mapping):
            items.append(CanonicalItem("message", {"role": "user", "content": str(message)}, "chat"))
            continue
        item = dict(message)
        if item.get("tool_calls"):
            items.append(CanonicalItem("message", item, "chat"))
            for call in item["tool_calls"]:
                if isinstance(call, Mapping):
                    fn = _copy_dict(call.get("function"))
                    items.append(CanonicalItem("function_call", {
                        "id": call.get("id", ""),
                        "call_id": call.get("id", ""),
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    }, "chat"))
        elif item.get("role") == "tool":
            items.append(CanonicalItem("function_call_output", {
                "call_id": item.get("tool_call_id", ""),
                "output": item.get("content", ""),
            }, "chat"))
        else:
            items.append(CanonicalItem("message", item, "chat"))
    options = {key: body[key] for key in ("temperature", "max_tokens", "top_p", "stream") if key in body}
    known = {"model", "messages", "tools", "tool_choice", "reasoning", "user", *options}
    return CanonicalRequest(
        model=str(body.get("model") or "flash"),
        input_items=tuple(items),
        tools=tuple(_copy_dict(tool) for tool in body.get("tools") or () if isinstance(tool, Mapping)),
        tool_choice=body.get("tool_choice", "auto"),
        options=options,
        extensions={key: body[key] for key in ("reasoning", "user") if key in body},
        envelope={key: value for key, value in body.items() if key not in known},
    )


def _content_for_chat(item: CanonicalItem, diagnostics: list[ConversionDiagnostic]) -> Any:
    data = item.data
    content = data.get("content", "")
    if isinstance(content, list):
        parts: list[Any] = []
        for part in content:
            if not isinstance(part, Mapping):
                parts.append(str(part))
                continue
            part_type = str(part.get("type") or "")
            if part_type in {"input_text", "text", "output_text"}:
                parts.append({"type": "text", "text": str(part.get("text") or "")})
            elif part_type in {"input_image", "image_url"}:
                image = part.get("image_url") or part.get("source") or part.get("url") or part
                if isinstance(image, str):
                    image = {"url": image}
                parts.append({"type": "image_url", "image_url": image})
            else:
                diagnostics.append(ConversionDiagnostic("unsupported_content_block", f"保留未知内容块：{part_type}", part_type))
                parts.append(json.dumps(dict(part), ensure_ascii=False, separators=(",", ":")))
        return parts
    return content


def request_to_chat(request: CanonicalRequest, *, strict: bool = True) -> EncodedRequest:
    messages: list[dict[str, Any]] = []
    diagnostics: list[ConversionDiagnostic] = []
    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})
    for item in request.input_items:
        data = item.data
        if item.type == "item_reference":
            # item_reference 是 Responses 原生续聊机制（引用同一请求内/前序的 item），
            # Chat 无对应表达。路由探测等非输出场景可安全跳过；严格场景（compat 面
            # 真实转换）仍按 error 拒绝，避免静默丢失上下文。
            if strict:
                diagnostics.append(ConversionDiagnostic(
                    "unsupported_item", f"不支持的 Responses item：{item.type}", item.type, "error"))
            else:
                diagnostics.append(ConversionDiagnostic(
                    "item_reference_skipped", "item_reference 在 Chat 表达中跳过", item.type, "warning"))
            continue
        if item.type == "message":
            message = {key: value for key, value in data.items() if key in {"role", "content", "name"}}
            message.setdefault("role", "user")
            message["content"] = _content_for_chat(item, diagnostics)
            # Responses message 元数据（id/status）在 Chat 无对应字段，显式诊断。
            dropped_keys = set(data.keys()) - {"role", "content", "name"}
            if dropped_keys:
                diagnostics.append(ConversionDiagnostic(
                    "message_metadata_dropped",
                    f"message 元数据在 Chat 表达中丢弃：{sorted(dropped_keys)}",
                    item.type,
                ))
            messages.append(message)
        elif item.type == "function_call":
            messages.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": data.get("call_id") or data.get("id") or "",
                "type": "function",
                "function": {"name": data.get("name", ""), "arguments": data.get("arguments", "{}")},
            }]})
        elif item.type == "function_call_output":
            output = data.get("output")
            if output is None:
                output = data.get("content", "")
            if isinstance(output, list):
                diagnostics.append(ConversionDiagnostic(
                    "structured_tool_output",
                    "结构化工具结果降级为 Chat tool.content 文本",
                    item.type,
                ))
                text_parts = [
                    str(part.get("text") or "")
                    for part in output
                    if isinstance(part, Mapping) and part.get("type") in {"text", "output_text", "input_text"}
                ]
                if len(text_parts) == len(output):
                    output = "\n".join(text_parts)
                else:
                    output = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
            messages.append({"role": "tool", "content": str(output), "tool_call_id": data.get("call_id", "")})
        elif item.type == "reasoning":
            # reasoning 降级时 encrypted_content 被静默丢弃，显式诊断。
            if data.get("encrypted_content"):
                diagnostics.append(ConversionDiagnostic(
                    "encrypted_content_dropped",
                    "reasoning encrypted_content 在 Chat 表达中丢弃",
                    item.type,
                ))
            diagnostics.append(ConversionDiagnostic("reasoning_downgrade", "reasoning item 无法由 Chat message 无损表达", item.type))
            messages.append({"role": "assistant", "content": str(data.get("summary") or data.get("content") or "")})
        elif item.type in {"input_image", "input_file"}:
            diagnostics.append(ConversionDiagnostic("media_downgrade", f"{item.type} 需要由 Chat 多模态能力承载", item.type))
            messages.append({"role": "user", "content": _content_for_chat(CanonicalItem("message", data), diagnostics)})
        else:
            diagnostics.append(ConversionDiagnostic("unsupported_item", f"不支持的 Responses item：{item.type}", item.type, "error"))
    body: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
        "tools": responses_tools_to_chat(request.tools),
        "tool_choice": request.tool_choice,
    }
    body.update(request.options)
    if "max_output_tokens" in body:
        body["max_tokens"] = body.pop("max_output_tokens")
    return EncodedRequest(body, tuple(diagnostics))


def request_to_responses(request: CanonicalRequest) -> EncodedRequest:
    diagnostics: list[ConversionDiagnostic] = []
    body: dict[str, Any] = {
        key: value for key, value in request.envelope.items()
        if key not in {"model", "input", "prompt", "conversation"}
    }
    body.update({"model": request.model, "input": [dict(item.data) for item in request.input_items]})
    if request.instructions:
        body["instructions"] = request.instructions
    if request.tools:
        body["tools"] = [dict(tool) for tool in request.tools]
    if request.tool_choice != "auto":
        body["tool_choice"] = request.tool_choice
    body.update(request.options)
    body.update(request.continuation)
    body.update(request.extensions)
    for item in request.input_items:
        if item.type == "function_call_output" and isinstance(item.data.get("output"), list):
            diagnostics.append(ConversionDiagnostic("structured_output_preserved", "保留结构化工具结果", item.type, "info"))
    return EncodedRequest(body, tuple(diagnostics))


def chat_response_to_responses(
    body: Mapping[str, Any], model: str, response_id: str | None = None,
) -> dict[str, Any]:
    """将 Chat JSON 响应编码为最小 Responses 响应。

    这是兼容面的输出编码器；原生 Responses 响应不会经过此函数，因此不会
    伪造上游的 item id 或 continuation 状态。
    """
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens", 0) or 0
    completion_tokens = usage.get("completion_tokens", 0) or 0
    response_usage: dict[str, Any] = {
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "input_tokens_details": {"cached_tokens": usage.get("cache_read_tokens", 0)},
    }
    if usage.get("completion_tokens_details"):
        response_usage["output_tokens_details"] = usage["completion_tokens_details"]
    if usage.get("cost_details"):
        response_usage["cost_details"] = usage["cost_details"]

    output: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if reasoning:
        output.append({
            "type": "reasoning", "id": f"rs_{uuid.uuid4().hex[:12]}",
            "summary": [{"type": "summary_text", "text": str(reasoning)}],
        })
    content = message.get("content") or ""
    if content:
        output.append({
            "type": "message", "id": f"msg_{uuid.uuid4().hex[:12]}",
            "role": "assistant", "content": [{"type": "output_text", "text": str(content)}],
        })
    for tool_call in message.get("tool_calls") or ():
        fn = tool_call.get("function") or {}
        call_id = tool_call.get("id") or tool_call.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"
        output.append({
            "type": "function_call", "id": tool_call.get("id") or call_id,
            "call_id": call_id, "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
        })
    return {
        "id": response_id or f"resp_{uuid.uuid4().hex[:12]}",
        "object": "response", "created": int(time.time()),
        "model": model, "usage": response_usage, "output": output,
    }
