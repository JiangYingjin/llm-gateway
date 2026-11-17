"""原生 Responses 流的事实聚合。

本模块只负责把 Responses 原始 event 累积为可供 adapter 组装的事实，不负责
HTTP/SSE 传输、候选切换或对外响应编码。这样原生流式和“上游 SSE 聚合为非流式”
两条入口共享同一套 output/tool/reasoning 语义。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(slots=True)
class NativeResponsesResult:
    """一段原生 Responses 流的聚合结果。"""

    raw_events: list[dict] = field(default_factory=list)
    response: dict = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    generation_id: str = ""
    error: str = ""


class NativeResponsesAccumulator:
    """将 Responses event 统一累积为原生结果事实。"""

    def __init__(self, error_from_chunk: Callable[[dict], str | None]):
        self.result = NativeResponsesResult()
        self._error_from_chunk = error_from_chunk
        self._calls_by_item: dict[str, dict] = {}

    def consume(self, chunk: dict) -> None:
        result = self.result
        result.raw_events.append(chunk)
        if not result.generation_id:
            result.generation_id = str(
                (chunk.get("response") or {}).get("id")
                or chunk.get("id")
                or ""
            )

        error = self._error_from_chunk(chunk)
        if error:
            result.error = error

        typ = str(chunk.get("type") or "")
        if typ == "response.output_text.delta":
            result.text_parts.append(str(chunk.get("delta") or ""))
        elif typ in {
            "response.reasoning_summary_text.delta",
            "response.reasoning.delta",
            "response.reasoning_text.delta",
        }:
            result.reasoning_parts.append(str(chunk.get("delta") or ""))
        elif typ == "response.output_item.added":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                call = {
                    "id": item.get("id", ""),
                    "call_id": item.get("call_id", ""),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": "",
                    },
                }
                result.tool_calls.append(call)
                key = str(item.get("id") or item.get("call_id") or "")
                if key:
                    self._calls_by_item[key] = call
        elif typ == "response.function_call_arguments.delta":
            call = self._find_call(chunk.get("item_id"))
            if call is not None:
                call["function"]["arguments"] += str(chunk.get("delta") or "")
        elif typ == "response.function_call_arguments.done":
            # 并行调用时上游只发 done（携带完整参数），delta 可能完全缺失
            call = self._find_call(chunk.get("item_id"))
            args = chunk.get("arguments")
            if call is not None and isinstance(args, str) and args:
                call["function"]["arguments"] = args
        elif typ == "response.output_item.done":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                call = self._find_call(item.get("id") or item.get("call_id"))
                args = item.get("arguments")
                if call is not None and isinstance(args, str) and args:
                    call["function"]["arguments"] = args
        elif typ in ("response.completed", "response.incomplete"):
            result.response = dict(chunk.get("response") or {})

    def _find_call(self, item_id) -> dict | None:
        key = str(item_id or "")
        call = self._calls_by_item.get(key)
        if call is None and self.result.tool_calls:
            call = self.result.tool_calls[-1]
        return call

    def finalize(self) -> NativeResponsesResult:
        """补齐聚合响应；不伪造缺失的上游 response。"""
        result = self.result
        if not result.response and not result.error:
            result.error = "上游未返回 response.completed"
        if result.response and not result.response.get("output"):
            output = []
            text = "".join(result.text_parts)
            if text:
                output.append({
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                })
            for call in result.tool_calls:
                fn = call.get("function") or {}
                output.append({
                    "type": "function_call",
                    "id": call.get("id", ""),
                    "call_id": call.get("call_id", ""),
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", ""),
                })
            result.response["output"] = output
        return result
