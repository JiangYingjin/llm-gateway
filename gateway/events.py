"""内部事件流契约（PROP-080）：协议无关的轻量消费层。

所有协议（openai-chat / openai-responses / gemini / 未来 codex-WS）只负责把上游字节
解析为统一的内部事件流；消费端（chat.gen / response）只认事件流。

本模块提供：
- EventKind / Event：类型安全、轻量不可变的事件模型
- aiter_event_chunks()：把事件流降级为现有 (value, type, usage) 三元组流，
  使 gen()/response.py 在迁移期间零改动（行为完全一致）。

设计要点：
- frozen dataclass + __slots__：每事件一次分配，适合高吞吐逐 token 场景
- payload 按 kind 判别（str / dict / list），杜绝「value 到底是 str 还是 list」二义
- USAGE 只在变化/结束时发，适配器挂到后续帧，替代「每帧重复、取 last」
- TOOL_CALL_START/END 提供事件边界；适配器折叠回旧 tool_call_delta / tool_calls 语义
- UPSTREAM_ERROR.phase（before_emit / after_emit）为 failover 语义预留
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, AsyncIterator, Optional

# 三元组 type 常量（与 providers/base.CHUNK_* 同值；此处本地定义，使 events 不依赖协议层
# 包，避免顶层循环 import：response/chat → events → providers.base → providers/__init__ → 协议 → events）
CHUNK_CONTENT = "content"
CHUNK_REASONING = "reasoning"
CHUNK_IMAGES = "images"
CHUNK_TOOL_CALLS = "tool_calls"
CHUNK_TOOL_CALL_DELTA = "tool_call_delta"
CHUNK_GENERATION_ID = "generation_id"
CHUNK_UPSTREAM_ERROR = "upstream_error"


class EventKind(StrEnum):
    TEXT_DELTA = "text_delta"             # payload: str（内容增量）
    REASONING_DELTA = "reasoning_delta"   # payload: str（思考增量）
    IMAGE_PART = "image_part"             # payload: dict（单个图像结果）
    TOOL_CALL_START = "tool_call_start"   # payload: {"index","id","name"}
    TOOL_CALL_DELTA = "tool_call_delta"   # payload: {"index","id","function":{"arguments"}}
    TOOL_CALL_END = "tool_call_end"       # payload: {"index","id","function":{"name","arguments"}}
    GENERATION_ID = "generation_id"       # payload: str（上游 generation id）
    USAGE = "usage"                       # payload: dict（网关统一 usage 格式）
    UPSTREAM_ERROR = "upstream_error"     # payload: str；meta["phase"] ∈ {before_emit, after_emit}
    DONE = "done"                         # payload: None（正常结束，StopAsyncIteration 语义显式化）
    ABORTED = "aborted"                   # payload: None（取消/中断）


@dataclass(frozen=True, slots=True)
class Event:
    """内部事件。kind 决定 payload 类型；usage 为当前用量快照；meta 挂请求级元数据。"""

    kind: EventKind
    payload: Any = None
    usage: Optional[dict] = None
    meta: dict = field(default_factory=dict)


# 构造辅助（让产出端少写重复样板）
def text_delta(text: str, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.TEXT_DELTA, text, usage)


def reasoning_delta(text: str, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.REASONING_DELTA, text, usage)


def image_part(img: dict, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.IMAGE_PART, img, usage)


def tool_call_start(index: int, call_id: str, name: str, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.TOOL_CALL_START, {"index": index, "id": call_id, "name": name}, usage)


def tool_call_delta(index: int, call_id: str, arguments_delta: str, usage: Optional[dict] = None) -> Event:
    return Event(
        EventKind.TOOL_CALL_DELTA,
        {"index": index, "id": call_id, "function": {"arguments": arguments_delta}},
        usage,
    )


def tool_call_end(index: int, call_id: str, name: str, arguments: str, usage: Optional[dict] = None) -> Event:
    return Event(
        EventKind.TOOL_CALL_END,
        {"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}},
        usage,
    )


def generation_id(gid: str, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.GENERATION_ID, gid, usage)


def usage_event(usage: dict) -> Event:
    return Event(EventKind.USAGE, usage)


def upstream_error(message: str, phase: str, usage: Optional[dict] = None) -> Event:
    return Event(EventKind.UPSTREAM_ERROR, message, usage, {"phase": phase})


def done_event(usage: Optional[dict] = None) -> Event:
    return Event(EventKind.DONE, None, usage)


def aborted_event() -> Event:
    return Event(EventKind.ABORTED)


def chunk_to_event(value, typ: str, usage: Optional[dict] = None, phase: str = "before_emit") -> Event:
    """三元组 (value, type, usage) → 内部事件（P2 消费端迁移的过渡反向映射）。

    供尚未事件流化的协议（openai_chat/gemini）在 gen() 统一消费事件流时转换；
    映射与 aiter_event_chunks 互逆（往返等价）。
    CHUNK_TOOL_CALLS（完整调用，openai_chat 结尾帧）→ TOOL_CALL_END。
    """
    if typ == CHUNK_REASONING:
        return Event(EventKind.REASONING_DELTA, value, usage)
    if typ == CHUNK_IMAGES:
        return Event(EventKind.IMAGE_PART, value, usage)  # value 可能是 list（整批）
    if typ == CHUNK_TOOL_CALL_DELTA:
        return Event(EventKind.TOOL_CALL_DELTA, value, usage)
    if typ == CHUNK_TOOL_CALLS:
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        d = value if isinstance(value, dict) else (value[0] if isinstance(value, list) else {})
        return Event(
            EventKind.TOOL_CALL_END,
            {"index": d.get("index", 0), "id": d.get("id", ""),
             "function": {"name": (d.get("function") or {}).get("name", ""),
                          "arguments": (d.get("function") or {}).get("arguments", "")}},
            usage,
        )
    if typ == CHUNK_GENERATION_ID:
        return Event(EventKind.GENERATION_ID, value, usage)
    if typ == CHUNK_UPSTREAM_ERROR:
        return Event(EventKind.UPSTREAM_ERROR, value, usage, {"phase": phase})
    return Event(EventKind.TEXT_DELTA, value, usage)  # CHUNK_CONTENT 及其它 → TEXT_DELTA


async def aiter_chunk_events(chunks) -> AsyncIterator[Event]:
    """三元组流 → 事件流（P2 消费端迁移过渡：协议仍产三元组时统一转事件）。

    gen()/response.py 消费端只认事件流；本适配器让未事件流化的协议（openai_chat/gemini）
    以及已内部适配的 openai_responses 都能被消费端直消费。CHUNK_TOOL_CALLS 的 list 逐元素
    转 TOOL_CALL_END（避免多工具调用丢失）。
    """
    async for chunk in chunks:
        if len(chunk) >= 3:
            value, typ, usage = chunk[0], chunk[1], chunk[2]
        elif len(chunk) >= 2:
            value, typ = chunk[0], chunk[1]
            usage = None
        else:
            value, usage = chunk[0], None
            typ = CHUNK_CONTENT
        if typ == CHUNK_TOOL_CALLS and isinstance(value, list):
            for d in value:
                yield chunk_to_event(d, CHUNK_TOOL_CALLS, usage)
        else:
            yield chunk_to_event(value, typ, usage)


async def aiter_event_chunks(events: AsyncIterator[Event]) -> AsyncIterator[tuple]:
    """事件流 → 现有 (value, type, usage) 三元组流（迁移期兼容适配器）。

    映射规则（与历史 openai_responses 产出逐帧等价）：
    - TEXT/REASONING/IMAGE/GENERATION_ID → 对应 CHUNK 帧（usage 挂当前快照）
    - TOOL_CALL_START → tool_call_delta 首帧（带 name）；TOOL_CALL_DELTA → 增量帧
    - TOOL_CALL_END → 累积完整工具调用，不在流中发出
    - DONE → flush：完整 tool_calls(CHUNK_TOOL_CALLS) + generation_id + 结尾空 content 帧
      （携带 final usage；流式下 gen() 因收到过 delta 不 yield CHUNK_TOOL_CALLS，行为不变）
    - UPSTREAM_ERROR → 直接抛 RuntimeError（phase 见 meta，由消费端/上层决策）
    """
    images: list = []
    tool_calls_map: dict[int, dict] = {}
    generation_id: str | None = None
    last_usage: dict | None = None

    async for ev in events:
        if ev.usage:
            last_usage = ev.usage
        k = ev.kind
        if k is EventKind.TEXT_DELTA:
            yield (str(ev.payload), CHUNK_CONTENT, last_usage)
        elif k is EventKind.REASONING_DELTA:
            yield (str(ev.payload), CHUNK_REASONING, last_usage)
        elif k is EventKind.IMAGE_PART:
            if isinstance(ev.payload, list):
                images.extend(ev.payload)
            else:
                images.append(ev.payload)
        elif k is EventKind.TOOL_CALL_START:
            p = ev.payload
            tool_calls_map[p["index"]] = {"id": p["id"], "name": p["name"], "arguments": ""}
            yield ({"index": p["index"], "id": p["id"], "type": "function",
                    "function": {"name": p["name"]}}, CHUNK_TOOL_CALL_DELTA, last_usage)
        elif k is EventKind.TOOL_CALL_DELTA:
            p = ev.payload
            entry = tool_calls_map.get(p["index"])
            if entry is not None:
                entry["arguments"] += p.get("function", {}).get("arguments", "")
            yield (p, CHUNK_TOOL_CALL_DELTA, last_usage)
        elif k is EventKind.TOOL_CALL_END:
            p = ev.payload
            tool_calls_map[p["index"]] = {"id": p["id"], "name": p["function"]["name"],
                                          "arguments": p["function"]["arguments"]}
        elif k is EventKind.GENERATION_ID:
            generation_id = str(ev.payload)
        elif k is EventKind.USAGE:
            last_usage = ev.payload or last_usage
        elif k is EventKind.UPSTREAM_ERROR:
            raise RuntimeError(str(ev.payload))
        elif k is EventKind.ABORTED:
            raise RuntimeError("request aborted")
        elif k is EventKind.DONE:
            break

    # DONE 结尾 flush（与历史协议结尾打包序列等价）
    if images:
        yield (images, CHUNK_IMAGES, last_usage)
    if tool_calls_map:
        ordered = list(tool_calls_map.values())
        yield ([{"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}} for c in ordered],
               CHUNK_TOOL_CALLS, last_usage)
    if generation_id:
        yield (generation_id, CHUNK_GENERATION_ID, last_usage)
    yield ("", CHUNK_CONTENT, last_usage)
