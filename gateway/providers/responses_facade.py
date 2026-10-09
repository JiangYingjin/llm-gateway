"""Responses 能力外观（跨协议 failover 适配）。

原生 Responses 执行面（``adapters/responses.py`` 的 ``_native_stream`` /
``_native_nonstream``）通过 ``provider.raw_stream`` / ``provider.raw_call`` 驱动叶子，
但只有 ``OpenAIResponsesProtocol`` 实现了这两个方法；chat / gemini 叶子只有 ``generate()``。
于是当 Responses 请求失败切换到 chat 协议叶子时，直接调用 ``raw_stream`` 就会抛
``AttributeError``，被误判为上游 retryable，进而给健康叶子打冷却并发误导性的故障通知。

本模块把「只有 ``generate()`` 的 provider」包装为具备 Responses 裸流 / 裸调用能力的
provider，使协议不匹配不再变成 AttributeError，也不需要让 failover 感知协议
（PROP-087：协议不应决定 failover，能力差异由 provider 层收敛）：

- ``raw_call``：Responses body → IR → Chat body → chat provider → ``chat_response_to_responses``
- ``raw_stream``：Responses body → IR → Chat body → 内部事件 → 合成原生 Responses SSE

合成事件字段与 ``responses_compat.encode_stream_response`` 保持同形，保证「兼容面」
与「原生面跨协议」两条路径对客户端呈现一致的 Responses 语义。跨协议天然有损
（``reasoning.encrypted_content``、原生 ``response.id``、``previous_response_id`` 等），
转换诊断经 IR 的 ``ConversionDiagnostic`` 显式记录，不静默丢弃。
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator, Mapping

from ..events import Event, EventKind
from ..ir import chat_response_to_responses, request_to_chat, responses_to_request

logger = logging.getLogger(__name__)

# 从上游错误消息里提取 HTTP 状态码（避免 import request_executor 造成循环依赖）
_STATUS_PATTERN = re.compile(r"\b(?:HTTP\s*)?(\d{3})\b")


class ResponsesFacadeError(RuntimeError):
    """跨协议外观无法完成的转换（网关内部能力问题，不是上游故障）。"""


def _status_from_message(message: str) -> int | None:
    match = _STATUS_PATTERN.search(message or "")
    if not match:
        return None
    try:
        code = int(match.group(1))
    except ValueError:
        return None
    return code if 100 <= code < 600 else None


def _event_usage(event) -> dict:
    """取出事件里的用量。

    chat / gemini 系 provider 用 ``events.usage_event`` 产出事件，用量放在 payload
    （``Event.usage`` 为空）；原生 responses provider 走 ``event.usage``。两种口径都要接住，
    否则跨协议合成的 ``response.completed`` 会带全 0 usage。
    """
    if event.kind is EventKind.USAGE and isinstance(event.payload, Mapping):
        return dict(event.payload)
    if isinstance(event.usage, Mapping):
        return dict(event.usage)
    return {}


def _chat_body(data: Mapping[str, Any]) -> dict:
    """Responses body → Chat Completions body（经 Canonical IR 的有损翻译）。"""
    encoded = request_to_chat(responses_to_request(dict(data)))
    for diagnostic in encoded.diagnostics:
        if diagnostic.severity in {"warning", "error"}:
            logger.warning("Responses 跨协议转换诊断: %s", diagnostic.message)
    errors = [d for d in encoded.diagnostics if d.severity == "error"]
    if errors:
        raise ResponsesFacadeError(
            "Responses 请求包含 Chat 兼容层无法表达的 item："
            + "；".join(d.message for d in errors)
        )
    return dict(encoded.body)


def _prepare_chat_call(
    inner, config: Mapping[str, Any], body: Mapping[str, Any]
) -> tuple[dict, dict]:
    """准备 chat provider 调用上下文与配置。

    OpenAIChatProtocol 等 chat/gemini provider 的 ``generate(config)`` 接收的是
    上游叶子配置（含 channel、base_url、api_key、model_name 等），而 messages / tools
    由协议实例上下文（``self.messages`` 等）持有。本函数完成双向对齐：
    1. 生成 ChatCompletions payload（用于提取规范化 messages / tools）；
    2. 将 messages / tools 同步注入 inner 实例（若具备对应属性）；
    3. 保留原始 config 的 channel/网络凭据，补齐 model_name / messages，返回合流后的 config。
    """
    payload = _chat_body(body)
    merged_config = dict(config)
    if not merged_config.get("model_name") and not merged_config.get("openrouter_model_name"):
        merged_config["model_name"] = (
            config.get("_leaf_model")
            or payload.get("model")
            or body.get("model")
            or ""
        )
    if hasattr(inner, "messages"):
        inner.messages = list(payload.get("messages") or [])
    if hasattr(inner, "tools") and "tools" in payload:
        inner.tools = list(payload.get("tools") or [])
    if hasattr(inner, "tool_choice") and "tool_choice" in payload:
        inner.tool_choice = payload.get("tool_choice")
    merged_config["messages"] = payload.get("messages", [])
    merged_config["model"] = payload.get("model", "")
    return payload, merged_config


def as_responses_provider(provider):
    """把 provider 规范化为具备 ``raw_stream`` / ``raw_call`` 的 Responses 能力外观。

    已经具备裸调用能力的 provider 原样返回（幂等）；只有 ``generate()`` 的 provider
    包装为 ``ResponsesOverChatProvider``。
    """
    if hasattr(provider, "raw_stream") and hasattr(provider, "raw_call"):
        return provider
    if not hasattr(provider, "generate"):
        raise ResponsesFacadeError(
            f"{type(provider).__name__} 既没有 raw_stream/raw_call，也没有 generate，无法驱动"
        )
    return ResponsesOverChatProvider(provider)


class ResponsesOverChatProvider:
    """把 chat 系 provider 包装成 Responses 裸流 / 裸调用外观。"""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __repr__(self) -> str:  # pragma: no cover - 仅调试可读性
        return f"ResponsesOverChatProvider({type(self._inner).__name__})"

    # ---- 非流式 ----------------------------------------------------------

    async def raw_call(self, config: dict, body: dict) -> tuple[int, dict, bytes, dict, str]:
        """Responses 非流式请求：聚合 chat 事件后编码为 Responses JSON。

        返回契约与 ``OpenAIResponsesProtocol.raw_call`` 一致：
        ``(status, headers, body_bytes, effective_payload, upstream_url)``。
        上游错误以 >=400 状态回传，使执行器按既有语义分类与切换。
        """
        payload, merged_config = _prepare_chat_call(self._inner, config, body)
        aggregate = await _collect_events(self._inner, merged_config)
        if aggregate.error:
            status = _status_from_message(aggregate.error) or 502
            content = json.dumps(
                {"error": {"message": aggregate.error}}, ensure_ascii=False
            ).encode("utf-8")
            return status, {"content-type": "application/json"}, content, payload, _upstream_url(config)
        completion = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "".join(aggregate.text_parts),
                    "reasoning_content": "".join(aggregate.reasoning_parts),
                    "tool_calls": [
                        {"id": call["id"], "type": "function", "function": call["function"]}
                        for call in aggregate.tool_calls
                    ],
                },
            }],
            "usage": aggregate.usage or {},
        }
        response = chat_response_to_responses(
            completion, str(payload.get("model") or body.get("model") or "")
        )
        content = json.dumps(response, ensure_ascii=False).encode("utf-8")
        return 200, {"content-type": "application/json"}, content, payload, _upstream_url(config)

    # ---- 流式 ------------------------------------------------------------

    async def raw_stream(self, config: dict, body: dict) -> AsyncIterator[dict]:
        """Responses 流式请求：把 chat 内部事件合成为原生 Responses SSE event。

        事件序列与 ``responses_compat.encode_stream_response`` 同形，满足
        ``NativeResponsesAccumulator`` 与 ``_native_stream_error`` 的消费契约
        （必须产出 ``response.completed`` 并携带完整 output / usage）。
        """
        payload, merged_config = _prepare_chat_call(self._inner, config, body)
        model = str(merged_config.get("model_name") or payload.get("model") or body.get("model") or "")
        created = int(time.time())
        resp_id = f"resp_{uuid.uuid4().hex[:12]}"
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        reasoning_id = f"rs_{uuid.uuid4().hex[:12]}"

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_started = False
        tool_calls: dict[int, dict] = {}
        usage: dict = {}

        yield {
            "type": "response.created",
            "response": {"id": resp_id, "object": "response", "created": created,
                         "model": model, "status": "in_progress"},
        }
        yield {"type": "response.in_progress", "response": {"id": resp_id}}
        yield {
            "type": "response.output_item.added", "output_index": 0,
            "item": {"id": msg_id, "type": "message", "role": "assistant", "content": []},
        }
        yield {
            "type": "response.content_part.added", "output_index": 0, "content_index": 0,
            "part": {"type": "output_text"},
        }

        async for event in self._inner.generate(merged_config):
            event_usage = _event_usage(event)
            if event_usage:
                usage = event_usage
            kind = event.kind
            if kind is EventKind.TEXT_DELTA:
                delta = str(event.payload or "")
                if not delta:
                    continue
                text_parts.append(delta)
                yield {
                    "type": "response.output_text.delta", "output_index": 0,
                    "content_index": 0, "item_id": msg_id, "delta": delta,
                }
            elif kind is EventKind.REASONING_DELTA:
                delta = str(event.payload or "")
                if not delta:
                    continue
                if not reasoning_started:
                    reasoning_started = True
                    yield {
                        "type": "response.output_item.added", "output_index": 1,
                        "item": {"id": reasoning_id, "type": "reasoning",
                                 "summary": [], "status": "in_progress"},
                    }
                    yield {
                        "type": "response.reasoning_summary_part.added", "item_id": reasoning_id,
                        "output_index": 1, "summary_index": 0, "part": {"type": "summary_text"},
                    }
                reasoning_parts.append(delta)
                yield {
                    "type": "response.reasoning_summary_text.delta", "item_id": reasoning_id,
                    "output_index": 1, "summary_index": 0, "delta": delta,
                }
            elif kind is EventKind.TOOL_CALL_START:
                index = int((event.payload or {}).get("index", 0))
                call_id = str((event.payload or {}).get("id") or f"call_{uuid.uuid4().hex[:12]}")
                name = str((event.payload or {}).get("name") or "")
                tool_calls[index] = {"id": call_id, "call_id": call_id, "name": name,
                                     "arguments": ""}
                yield {
                    "type": "response.output_item.added",
                    "output_index": index + (2 if reasoning_started else 1),
                    "item": {"type": "function_call", "id": call_id, "call_id": call_id,
                             "name": name},
                }
            elif kind is EventKind.TOOL_CALL_DELTA:
                payload_delta = event.payload or {}
                index = int(payload_delta.get("index", 0))
                arguments = str((payload_delta.get("function") or {}).get("arguments") or "")
                item = tool_calls.get(index)
                if item is None:
                    call_id = str(payload_delta.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                    item = {"id": call_id, "call_id": call_id, "name": "", "arguments": ""}
                    tool_calls[index] = item
                    yield {
                        "type": "response.output_item.added",
                        "output_index": index + (2 if reasoning_started else 1),
                        "item": {"type": "function_call", "id": call_id, "call_id": call_id,
                                 "name": ""},
                    }
                if arguments:
                    item["arguments"] += arguments
                    yield {
                        "type": "response.function_call_arguments.delta", "item_id": item["id"],
                        "output_index": index + (2 if reasoning_started else 1),
                        "delta": arguments,
                    }
            elif kind is EventKind.TOOL_CALL_END:
                payload_end = event.payload or {}
                index = int(payload_end.get("index", 0))
                function = payload_end.get("function") or {}
                item = tool_calls.get(index)
                if item is None:
                    call_id = str(payload_end.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                    item = {"id": call_id, "call_id": call_id, "name": "", "arguments": ""}
                    tool_calls[index] = item
                    yield {
                        "type": "response.output_item.added",
                        "output_index": index + (2 if reasoning_started else 1),
                        "item": {"type": "function_call", "id": call_id, "call_id": call_id,
                                 "name": ""},
                    }
                if function.get("name") and not item["name"]:
                    item["name"] = str(function["name"])
                # 仅当上游未提供增量分片（部分协议只在结尾打包完整调用）时才补发参数
                if not item["arguments"] and function.get("arguments"):
                    item["arguments"] = str(function["arguments"])
                    yield {
                        "type": "response.function_call_arguments.delta", "item_id": item["id"],
                        "output_index": index + (2 if reasoning_started else 1),
                        "delta": item["arguments"],
                    }
            elif kind is EventKind.UPSTREAM_ERROR:
                yield {"type": "error", "error": {"message": str(event.payload or "上游错误")}}
                return
            elif kind is EventKind.ABORTED:
                yield {"type": "error", "error": {"message": "请求已中断"}}
                return
            elif kind is EventKind.DONE:
                break

        text = "".join(text_parts)
        reasoning_text = "".join(reasoning_parts)
        output: list[dict] = []
        if text:
            output.append({"type": "message", "id": msg_id, "role": "assistant",
                           "status": "completed",
                           "content": [{"type": "output_text", "text": text}]})
        if reasoning_started:
            output.append({"type": "reasoning", "id": reasoning_id, "status": "completed",
                           "summary": [{"type": "summary_text", "text": reasoning_text}]})
        for item in tool_calls.values():
            output.append({"type": "function_call", "id": item["id"], "call_id": item["call_id"],
                           "name": item["name"], "arguments": item["arguments"]})

        if reasoning_started:
            yield {
                "type": "response.reasoning_summary_text.done", "item_id": reasoning_id,
                "output_index": 1, "summary_index": 0, "text": reasoning_text,
            }
            yield {
                "type": "response.reasoning_summary_part.done", "item_id": reasoning_id,
                "output_index": 1, "summary_index": 0,
                "part": {"type": "summary_text", "text": reasoning_text},
            }
            yield {
                "type": "response.output_item.done", "output_index": 1,
                "item": {"type": "reasoning", "id": reasoning_id, "status": "completed",
                         "summary": [{"type": "summary_text", "text": reasoning_text}]},
            }
        yield {
            "type": "response.output_text.done", "output_index": 0, "content_index": 0,
            "item_id": msg_id, "text": text,
        }
        yield {
            "type": "response.content_part.done", "output_index": 0, "content_index": 0,
            "part": {"type": "output_text", "text": text},
        }
        if text:
            yield {
                "type": "response.output_item.done", "output_index": 0,
                "item": {"type": "message", "id": msg_id, "role": "assistant",
                         "status": "completed",
                         "content": [{"type": "output_text", "text": text}]},
            }
        for index, item in tool_calls.items():
            yield {
                "type": "response.output_item.done",
                "output_index": index + (2 if reasoning_started else 1),
                "item": {"type": "function_call", "id": item["id"], "call_id": item["call_id"],
                         "name": item["name"], "arguments": item["arguments"]},
            }
        yield {
            "type": "response.completed",
            "response": {"id": resp_id, "object": "response", "created": created,
                         "model": model, "status": "completed",
                         "usage": _responses_usage(usage), "output": output},
        }


class _Aggregate:
    __slots__ = ("text_parts", "reasoning_parts", "tool_calls", "usage", "error", "generation_id")

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: list[dict] = []
        self.usage: dict = {}
        self.error: str = ""
        self.generation_id: str = ""


async def _collect_events(provider, config: dict) -> _Aggregate:
    """消费 chat provider 的内部事件流并聚合为 Responses 所需事实。"""
    aggregate = _Aggregate()
    tool_index: dict[int, dict] = {}
    async for event in provider.generate(config):
        event_usage = _event_usage(event)
        if event_usage:
            aggregate.usage = event_usage
        kind = event.kind
        if kind is EventKind.TEXT_DELTA:
            aggregate.text_parts.append(str(event.payload or ""))
        elif kind is EventKind.REASONING_DELTA:
            aggregate.reasoning_parts.append(str(event.payload or ""))
        elif kind is EventKind.TOOL_CALL_START:
            index = int((event.payload or {}).get("index", 0))
            call_id = str((event.payload or {}).get("id") or f"call_{uuid.uuid4().hex[:12]}")
            tool_index[index] = {"id": call_id, "type": "function",
                                 "function": {"name": str((event.payload or {}).get("name") or ""),
                                              "arguments": ""}}
        elif kind is EventKind.TOOL_CALL_DELTA:
            payload_delta = event.payload or {}
            index = int(payload_delta.get("index", 0))
            entry = tool_index.setdefault(
                index,
                {"id": str(payload_delta.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                 "type": "function", "function": {"name": "", "arguments": ""}},
            )
            entry["function"]["arguments"] += str(
                (payload_delta.get("function") or {}).get("arguments") or ""
            )
        elif kind is EventKind.TOOL_CALL_END:
            payload_end = event.payload or {}
            index = int(payload_end.get("index", 0))
            function = payload_end.get("function") or {}
            entry = tool_index.setdefault(
                index,
                {"id": str(payload_end.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                 "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if function.get("name") and not entry["function"]["name"]:
                entry["function"]["name"] = str(function["name"])
            if not entry["function"]["arguments"] and function.get("arguments"):
                entry["function"]["arguments"] = str(function["arguments"])
        elif kind is EventKind.GENERATION_ID:
            aggregate.generation_id = str(event.payload or "")
        elif kind is EventKind.UPSTREAM_ERROR:
            aggregate.error = str(event.payload or "上游错误")
            break
        elif kind is EventKind.ABORTED:
            aggregate.error = "请求已中断"
            break
        elif kind is EventKind.DONE:
            break
    aggregate.tool_calls = list(tool_index.values())
    return aggregate


def _responses_usage(usage: Mapping[str, Any] | None) -> dict:
    """网关统一 usage → Responses usage（与 ``chat_response_to_responses`` 同口径）。"""
    usage = usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    response_usage: dict[str, Any] = {
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "input_tokens_details": {"cached_tokens": usage.get("cache_read_tokens", 0) or 0},
    }
    if usage.get("completion_tokens_details"):
        response_usage["output_tokens_details"] = usage["completion_tokens_details"]
    return response_usage


def _upstream_url(config: Mapping[str, Any]) -> str:
    return str(config.get("base_url") or "")
