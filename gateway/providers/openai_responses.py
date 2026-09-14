"""OpenAI Responses API Provider — 通用 Responses 端点上游（默认 rawchat.cn）.

与 OpenAIChatCompletionsProvider 的区别：上游走 `POST {base_url}/responses`（Responses 协议），
而不是 `/chat/completions`。适用于 rawchat 等只开放 Responses API 的中转站。

使用 httpx.AsyncClient（原生异步流式）：async 生成器直接 yield，无线程池 / queue 桥接；
客户端断开或 TTFT 超时经 task 取消 → AsyncClient aclose 干净关流。

图像输入：http(s) 图片 URL 会在本地预下载转为 data URL（rawchat 等服务端下载外部
图片常被目标站拒绝），data URL 原样透传。

传输（PROP-082/084）：默认 SSETransport；Codex 订阅（oauth_provider + transport=websocket/auto）
走 WebSocketTransport（连接池 + previous_response_id 增量续聊 + auto 降级），两者产同一事件流。
"""

import asyncio
import base64
import json
import logging
import os
import platform as _platform
import time
import uuid
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from ..messages import build_responses_input
from ..secrets import RAWCHAT_BASE_URL, RAWCHAT_API_KEY
from ..settings import USD_TO_CNY_EXCHANGE_RATE
from ..redis import rd
from ..http_client import get_client
from ..events import Event, EventKind
from ..credentials import build_credential_provider
from .base import (
    stream_log,
)
from .channel import resolve_channel
from .transport import SSETransport, UpstreamHTTPError
from .ws_transport import (
    WS_POOL, aiter_ws_json, is_ws_fallback, record_ws_fallback,
)

logger = logging.getLogger(__name__)

_TTFT_TIMEOUT = 8.0
_TTFT_RETRIES = 8
_WS_IDLE_TIMEOUT = 300.0  # WS 事件间空闲上限（秒）

# WS 传输观测（PROP-082 §8）：增量/全量请求、连接复用/新建、降级计数
WS_STATS = {"requests": 0, "delta_requests": 0, "full_requests": 0,
            "connections_reused": 0, "connections_created": 0, "fallbacks": 0}

_REASONING_TYPES = ("response.reasoning_summary_text.delta", "response.reasoning.delta", "response.reasoning_text.delta")


def _is_ws_401(e: Exception) -> bool:
    """WS 建连异常是否认证失败（HTTP 401 / unauthorized）。"""
    code = getattr(e, "status_code", None)
    if code == 401:
        return True
    msg = str(e).lower()
    return "401" in msg or "unauthorized" in msg or "token_expired" in msg


class UpstreamResponsesError(RuntimeError):
    """OpenAI Responses 上游在 HTTP 200 SSE 流内报告的失败。"""


class TTFTTimeoutError(UpstreamResponsesError):
    """上游请求发出后，超过阈值仍未收到首个有效输出事件。"""


def _sse_error_message(chunk: dict) -> str | None:
    """将 Responses SSE 中的显式失败终态转换为统一错误文本。"""
    typ = str(chunk.get("type") or "")
    if typ == "proxy.upstream_error":
        message = chunk.get("message") or "Responses proxy upstream error"
        upstream = chunk.get("upstream_body")
        return f"{message}: {upstream[:500]}" if upstream else message

    response = chunk.get("response") or {}
    status = str(response.get("status") or "").lower()
    # ⚠️ response.incomplete 不是错误：它是「生成提前停止」的正常终态（OpenAI Responses 规范），
    # 常见原因是 max_output_tokens 截断（推理模型尤甚：预算被 reasoning token 吃光）。
    # 之前把它当错误会把已产出的内容/用量整体丢弃并触发 failover，代价是重复计费与更长延迟。
    # 只有 response.failed / cancelled / error 才是真错误（其 response.error 带原因）。
    is_error = (
        typ == "error"
        or typ.endswith((".error", ".failed", ".cancelled"))
        or status in {"failed", "cancelled", "error"}
    )
    if not is_error:
        return None

    error = response.get("error") or chunk.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else str(error)
    return message or f"Responses SSE error event: {typ or status or 'unknown'}"


def _incomplete_reason(chunk: dict) -> str:
    """response.incomplete 的停止原因（如 max_output_tokens / content_filter）。"""
    response = chunk.get("response") or {}
    details = response.get("incomplete_details") or chunk.get("incomplete_details") or {}
    return str(details.get("reason") or "") if isinstance(details, dict) else ""


def usage_from_responses(u: dict | None) -> dict:
    if not u:
        return {}
    # OpenAI Responses usage：input_tokens 为总输入（含缓存命中部分），
    # input_tokens_details.cached_tokens 为其中的缓存命中 token。
    in_tok = int(u.get("input_tokens") or 0)
    det = u.get("input_tokens_details") or {}
    cached = int(det.get("cached_tokens") or 0)
    out_tok = int(u.get("output_tokens") or 0)
    out_det = u.get("output_tokens_details") or {}
    reasoning = int(out_det.get("reasoning_tokens") or 0)
    usage = {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "cache_read_tokens": cached,
        "input_tokens": max(0, in_tok - cached),
    }
    if reasoning:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return usage


def _attach_pricing(usage: dict, config: dict) -> dict:
    pricing = config.get("pricing")
    if not pricing:
        return usage
    rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
    cb = pricing(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                 usage.get("cache_read_tokens", 0))
    cr_usd = cb.get("cache_read_usd", 0)
    usage["cost_breakdown"] = {
        **cb,
        "total_cny": cb["total_usd"] * rate,
        "input_cny": cb["input_usd"] * rate,
        "completion_cny": cb["completion_usd"] * rate,
        "cache_read_cny": cr_usd * rate,
    }
    usage["cost"] = cb["total_usd"] * rate
    usage["cost_details"] = {"upstream_inference_cost": cb["total_usd"],
                             "upstream_inference_prompt_cost": cb["input_usd"],
                             "upstream_inference_completions_cost": cb["completion_usd"],
                             "upstream_inference_cost_cny": cb["total_usd"] * rate}
    return usage


def _tools_to_responses(tools: list, *, keep_other: bool = False) -> list:
    """OpenAI Chat Completions tools → Responses API tools（function 定义平铺）。

    keep_other=True（Codex 官方通道）时保留 web_search 等内置工具透传；
    其余上游（方舟/DeepSeek/Kimi 等）不识别非 function 工具，过滤避免 400。
    """
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            fn = t.get("function") or {}
            name = fn.get("name", "")
            if not name:
                continue
            item = {"type": "function", "name": name,
                    "description": fn.get("description", "") or "",
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}}}
            if fn.get("strict") is not None:
                item["strict"] = fn["strict"]
            out.append(item)
        elif keep_other:
            out.append(dict(t))
    return out


def _pi_user_agent() -> str:
    """复刻 Pi getPiUserAgent：pi (<platform> <release>; <arch>)。

    Node arch 为 x64（非 Python 的 x86_64），映射以与 Pi 逐字符一致。
    """
    arch = _platform.machine().replace("x86_64", "x64").replace("AMD64", "x64")
    return f"pi ({_platform.system().lower()} {_platform.release()}; {arch})"


def _uuid7() -> str:
    """生成 RFC 9562 v7 UUID（时间有序，与 Pi 的 uuidv7 同型）。Python 3.13 无内置，手动构造。"""
    ms = int(time.time() * 1000) & ((1 << 48) - 1)
    b = bytearray(ms.to_bytes(6, "big") + os.urandom(10))
    b[6] = (b[6] & 0x0F) | 0x70  # version 7
    b[8] = (b[8] & 0x3F) | 0x80  # variant 10
    return str(uuid.UUID(bytes=bytes(b)))


def _extract_instructions(messages: list) -> str:
    """从 messages 提取 system/developer 内容 → Responses `instructions` 字段（复刻 Pi systemPrompt 语义）。"""
    parts = []
    for m in messages:
        if m.get("role") not in ("system", "developer"):
            continue
        c = m.get("content")
        if isinstance(c, str):
            if c.strip():
                parts.append(c)
        elif isinstance(c, list):
            for item in c:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
    return "\n".join(parts).strip() or "You are a helpful assistant."


def _codex_normalize_input(items: list) -> list:
    """对齐 Codex Responses input schema 与 Pi 的消息形态。"""
    out = []
    for item in items:
        it = dict(item)
        if it.get("type") == "message" and it.get("role") in ("user", "system", "developer"):
            it.pop("type", None)
        elif it.get("type") == "reasoning":
            content = it.pop("content", None)
            summary = it.get("summary")
            if not summary and isinstance(content, list):
                summary = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text") or part.get("summary_text")
                    if text:
                        summary.append({"type": "summary_text", "text": str(text)})
            it["summary"] = summary or [{"type": "summary_text", "text": " "}]
        out.append(it)
    return out


async def _materialize_images(messages: list) -> list:
    """把 http(s) 图片 URL 预下载转为 data URL（rawchat 服务端下载外部图片不稳定）。

    data URL / 其它内容原样保留；下载失败保留原 URL（rawchat 会再尝试一次）。
    """
    out = []
    client = get_client(None)
    for msg in messages:
        msg = dict(msg)
        content = msg.get("content")
        if isinstance(content, list):
            new_content = []
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("image_url", "input_image"):
                    raw = item.get("image_url")
                    url = raw.get("url", raw) if isinstance(raw, dict) else raw
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        try:
                            resp = await client.get(url, timeout=httpx.Timeout(15.0), follow_redirects=True)
                            if resp.status_code == 200 and resp.content:
                                ctype = (resp.headers.get("content-type") or "image/jpeg").split(";")[0]
                                data_url = f"data:{ctype};base64,{base64.b64encode(resp.content).decode()}"
                                item = dict(item)
                                if isinstance(item.get("image_url"), dict):
                                    item["image_url"] = {**item["image_url"], "url": data_url}
                                else:
                                    item["image_url"] = data_url
                            else:
                                logger.warning("图片下载失败 %s: HTTP %s", url, resp.status_code)
                        except Exception as e:  # noqa: BLE001
                            logger.warning("图片下载异常 %s: %s", url, e)
                    new_content.append(item)
                else:
                    new_content.append(item)
            msg["content"] = new_content
        out.append(msg)
    return out


# ---- 增量续聊（复刻 Pi getCachedWebSocketInputDelta / buildCachedWebSocketRequestBody）----

def _request_body_without_input(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in ("input", "previous_response_id")}


def _json_eq(a, b) -> bool:
    return json.dumps(a, ensure_ascii=False, sort_keys=True) == json.dumps(b, ensure_ascii=False, sort_keys=True)


def _get_input_delta(body: dict, cont: dict) -> list | None:
    """body 相对 continuation 的增量 input。失配返回 None（回退全量）。"""
    if not _json_eq(_request_body_without_input(body), _request_body_without_input(cont["last_request_body"])):
        return None
    current = body.get("input") or []
    baseline = list((cont["last_request_body"].get("input") or [])) + list(cont.get("last_response_items") or [])
    if len(current) < len(baseline):
        return None
    if not _json_eq(current[:len(baseline)], baseline):
        return None
    return current[len(baseline):]


def _build_cached_body(conn, body: dict) -> dict:
    """增量请求体：仅新增 input + previous_response_id。失配清 continuation 回退全量。"""
    cont = conn.continuation
    if not cont:
        return body
    delta = _get_input_delta(body, cont)
    if not delta or not cont.get("last_response_id"):
        conn.continuation = None
        return body
    return {**body, "previous_response_id": cont["last_response_id"], "input": delta}


def _output_to_input_items(text: str, tool_calls: list, reasoning: str) -> list:
    """本轮输出（text/tool_calls/reasoning）→ ResponseInput items（与 build_responses_input 的
    assistant 表示逐字节一致，供增量续聊前缀匹配）。"""
    items = []
    if reasoning and reasoning.strip():
        items.append({"type": "reasoning",
                      "summary": [{"type": "summary_text", "text": reasoning}]})
    if text and text.strip():
        items.append({"type": "message", "role": "assistant",
                      "content": [{"type": "output_text", "text": text}]})
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        items.append({"type": "function_call", "call_id": tc.get("id", ""),
                      "name": fn.get("name", ""),
                      "arguments": fn.get("arguments", "{}")})
    return items


# ---- 公共 payload / 事件流（SSE 与 WS 共用）----

async def _build_payload(config: dict, model_name: str, messages: list,
                         tools: list, tool_choice: str, *, session: Optional[str] = None) -> dict:
    """构造 Responses 请求体。Codex 路径（oauth_provider）逐字段复刻 Pi buildRequestBody。

    Codex 专属（Pi 一致）：store:false、text.verbosity、include reasoning.encrypted_content、
    prompt_cache_key(=sessionId)、tool_choice:auto、parallel_tool_calls:true、
    instructions（system prompt，input 不含 system/developer）。
    """
    reasoning = config.get("reasoning")
    thinking = bool(isinstance(reasoning, dict) and reasoning.get("effort")
                    and str(reasoning.get("effort")).lower() != "none")
    is_codex = bool(config.get("oauth_provider"))
    if is_codex:
        # Pi includeSystemPrompt:false：system/developer 只进 instructions，不进 input
        body_messages = [m for m in await _materialize_images(messages)
                         if m.get("role") not in ("system", "developer")]
    else:
        body_messages = await _materialize_images(messages)
    payload: Dict[str, Any] = {
        "model": model_name,
        "input": build_responses_input(body_messages, thinking=thinking),
        "stream": True,
    }
    if is_codex:
        payload["input"] = _codex_normalize_input(payload["input"])
        if not payload["input"]:
            payload["input"] = [{"role": "user", "content": [{"type": "input_text", "text": " "}]}]
    if not is_codex:
        payload["max_output_tokens"] = config.get("max_tokens") or 8192
    else:
        # Codex 订阅后端逐字段复刻 Pi（PROP-081/084；缺失/多余字段曾致 400）
        payload["store"] = False
        payload["text"] = {"verbosity": "low"}
        payload["include"] = ["reasoning.encrypted_content"]
        payload["tool_choice"] = tool_choice or "auto"
        payload["parallel_tool_calls"] = True
        tier = config.get("service_tier")
        if tier:
            # Codex Fast mode = priority 服务层级（mjakl/pi-openai-fast 同实现；实测 200）
            payload["service_tier"] = tier
        if session:
            # Pi 实测（劫持）：prompt_cache_key = session id 原值（含非 UUID），不派生
            payload["prompt_cache_key"] = session
        payload["instructions"] = _extract_instructions(messages)
    if reasoning and reasoning.get("effort"):
        # 显式发送（含 effort=none）：deepseek 等服务端默认思考，不发字段≠关闭思考
        effort = reasoning["effort"]
        payload["reasoning"] = {"effort": effort,
                                "summary": "auto"} if is_codex else {"effort": effort}
    temp = config.get("temperature")
    if temp:
        payload["temperature"] = temp
    for k in ("stop", "extra_body", "modalities"):
        v = config.get(k)
        if v:
            payload[k] = v
    if tools:
        payload["tools"] = _tools_to_responses(tools, keep_other=is_codex)
        if not is_codex and tool_choice and tool_choice != "auto":
            payload["tool_choice"] = tool_choice
    return payload


async def _iter_responses_events(chunks, *, config: dict, model_name: str,
                                 upstream_url: str, payload: dict) -> AsyncIterator[Event]:
    """上游 JSON chunk 流 → 内部事件流（PROP-080/082；SSE 与 WS 共用同一分派）。"""
    raw_events: list = []
    last_raw_usage: dict | None = None
    _generation_id = ""

    def _write_log(err_msg: str = "") -> None:
        stream_log("openai-responses", config, model_name, upstream_url, payload,
                   status_code=500 if err_msg else 200,
                   raw_events=raw_events, error_message=err_msg)

    tool_calls: list = []
    current_call: dict | None = None
    completed = False
    last_event_type = ""
    last_reasoning_summary: tuple | None = None

    async for chunk in chunks:
        raw_events.append(chunk)
        if not _generation_id:
            _generation_id = chunk.get("response", {}).get("id", "") or chunk.get("id", "")
            if _generation_id:
                yield Event(EventKind.GENERATION_ID, _generation_id)
        typ = chunk.get("type", "")
        last_event_type = typ
        error_message = _sse_error_message(chunk)
        if error_message:
            raise UpstreamResponsesError(error_message)
        if typ == "response.completed":
            completed = True
            last_raw_usage = (chunk.get("response") or {}).get("usage")
            yield Event(EventKind.USAGE, usage_from_responses(last_raw_usage))
        elif typ == "response.incomplete":
            # 正常终态（生成提前停止）：保留已产出内容与用量，不触发 failover。
            completed = True
            incomplete_reason = _incomplete_reason(chunk)
            last_raw_usage = (chunk.get("response") or {}).get("usage")
            logger.warning("上游 Responses 提前结束（incomplete，reason=%s）——保留已产出内容",
                           incomplete_reason or "unknown")
            yield Event(EventKind.USAGE, usage_from_responses(last_raw_usage))
        elif typ == "response.output_item.added":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                current_call = {"id": item.get("id", ""), "name": item.get("name", ""), "arguments": ""}
                tool_calls.append(current_call)
                yield Event(EventKind.TOOL_CALL_START,
                            {"index": len(tool_calls) - 1, "id": current_call["id"],
                             "name": current_call["name"]})
        elif typ == "response.function_call_arguments.delta":
            if current_call is not None:
                current_call["arguments"] += chunk.get("delta", "")
                yield Event(EventKind.TOOL_CALL_DELTA,
                            {"index": len(tool_calls) - 1, "id": current_call["id"],
                             "function": {"arguments": chunk.get("delta", "")}})
        elif typ == "response.output_text.delta":
            delta = chunk.get("delta", "")
            if delta:
                yield Event(EventKind.TEXT_DELTA, delta)
        elif typ in _REASONING_TYPES:
            delta = chunk.get("delta", "")
            item_id = chunk.get("item_id")
            summary_index = chunk.get("summary_index")
            summary_key = (item_id, summary_index)
            if delta:
                if last_reasoning_summary is not None and summary_key != last_reasoning_summary:
                    yield Event(EventKind.REASONING_DELTA, "\n\n")
                last_reasoning_summary = summary_key
                yield Event(EventKind.REASONING_DELTA, delta)
        elif typ in ("response.output_image.delta", "response.output_image.done"):
            item = chunk.get("item") or chunk.get("part") or {}
            img_url = (item.get("image_url") or {}).get("url", "") if isinstance(item.get("image_url"), dict) else item.get("image_url", "")
            b64 = item.get("image_bytes") or item.get("b64_json")
            if img_url or b64:
                yield Event(EventKind.IMAGE_PART,
                            {"url": img_url, "b64_json": b64} if b64 else {"url": img_url})

    if not completed:
        suffix = f" (last event: {last_event_type})" if last_event_type else ""
        raise UpstreamResponsesError(f"Responses stream ended without response.completed{suffix}")

    final_usage = _attach_pricing(usage_from_responses(last_raw_usage), config)
    # 完整工具调用以 TOOL_CALL_END 发出（消费端 gen 的 tcl 累积依赖它）
    for i, tc in enumerate(tool_calls):
        yield Event(EventKind.TOOL_CALL_END,
                    {"index": i, "id": tc["id"],
                     "function": {"name": tc["name"], "arguments": tc["arguments"]}})
    # 空 content 哨兵帧带 final usage（与 openai_chat 一致，供 response 组装 usage 帧）
    yield Event(EventKind.TEXT_DELTA, "", final_usage)
    yield Event(EventKind.USAGE, final_usage)
    yield Event(EventKind.DONE, None, final_usage)
    _write_log()


class OpenAIResponsesProtocol:
    """OpenAI Responses 协议（PROP-070）：构造 responses payload + 事件流 + CHUNK。
    通道由 channel 层解析并入 config；协议不内置默认通道（保留 RAWCHAT 默认作安全网）。
    transport：sse（默认）/ websocket / auto（PROP-082，Codex 增量续聊）。
    """

    def __init__(self, ctx):
        self.messages = ctx.messages
        self.tools = ctx.tools
        self.tool_choice = ctx.tool_choice
        self.session = ctx.session  # WS 连接池 session 键 + 增量续聊键（PROP-020/082）

    def _prepare_raw_request(self, config: dict, body: dict, *, stream: bool):
        """准备原生 Responses 请求。

        `/v1/responses` 的请求不能复用 `_build_payload`：后者是给 Chat
        Completions 消费端生成 Responses 请求的兼容构造器，会丢弃 input
        item、include、metadata、previous_response_id 等字段。原生路径只
        改写已经解析出的上游模型名与 stream 标志，其余字段全部保留。
        """
        config = resolve_channel(config)
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config")

        payload = dict(body)
        payload["model"] = model_name
        payload["stream"] = stream

        base_url = (config.get("base_url") or RAWCHAT_BASE_URL).rstrip("/")
        upstream_path = config.get("path") or "/responses"
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path
        upstream_url = f"{base_url}{upstream_path}"

        headers = {"Content-Type": "application/json"}
        headers.update(config.get("_channel_headers") or {})
        if stream:
            headers["Accept"] = "text/event-stream"

        zstd_body: bytes | None = None
        if config.get("oauth_provider"):
            # Codex backend 在 Responses 语义之上有一组协议默认值。原生
            # 透传仍保留客户端显式字段，只补齐缺省项，避免普通 Responses
            # 客户端因省略 `store` 等字段收到 400。
            payload.setdefault("store", False)
            payload.setdefault("include", ["reasoning.encrypted_content"])
            payload.setdefault("text", {"verbosity": "low"})
            payload.setdefault("tool_choice", "auto")
            payload.setdefault("parallel_tool_calls", True)
            # ChatGPT Codex backend 当前不接受 Responses 公共字段
            # `max_output_tokens`；现有 Codex 专用构造器同样不发送它。
            payload.pop("max_output_tokens", None)
            provider = build_credential_provider(config)
            headers.update(provider.auth_headers(config))
            headers["OpenAI-Beta"] = "responses=experimental"
            headers["User-Agent"] = _pi_user_agent()
            headers["Accept-Encoding"] = "gzip, deflate"
            if self.session:
                headers["session-id"] = self.session
                headers["x-client-request-id"] = self.session
            if config.get("use_zstd"):
                try:
                    import zstandard
                except ModuleNotFoundError:
                    # zstd 是 Codex 的可选请求优化，不应成为整个 Responses
                    # 链路的硬依赖；缺少扩展时回退到普通 JSON 请求。
                    logger.warning("zstandard 未安装，Codex Responses 请求回退为未压缩 JSON")
                else:
                    zstd_body = zstandard.ZstdCompressor(level=3).compress(
                        json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                    headers["Content-Encoding"] = "zstd"
        else:
            headers["Authorization"] = f"Bearer {config.get('api_key') or RAWCHAT_API_KEY}"

        return config, payload, upstream_url, headers, zstd_body

    async def raw_stream(self, config: dict, body: dict) -> AsyncIterator[dict]:
        """原生 Responses SSE：产出上游 JSON event，不经过内部事件降级。"""
        config, payload, upstream_url, headers, zstd_body = self._prepare_raw_request(
            config, body, stream=True)
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None
        transport = SSETransport(
            proxy=proxy,
            connect_retries=0 if config.get("oauth_provider") else 2,
        )
        async for chunk in transport.stream(
            upstream_url, headers, payload, body=zstd_body):
            yield chunk

    async def raw_call(self, config: dict, body: dict) -> tuple[int, dict, bytes, dict, str]:
        """原生 Responses 非流式请求。

        返回 `(status, headers, body_bytes, effective_payload, upstream_url)`，
        由适配器负责透传 HTTP 状态与响应体，并统一记录观测数据。
        """
        config, payload, upstream_url, headers, zstd_body = self._prepare_raw_request(
            config, body, stream=False)
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None
        client = get_client(proxy)
        if zstd_body is not None:
            req = client.build_request("POST", upstream_url, headers=headers,
                                       content=zstd_body)
        else:
            req = client.build_request("POST", upstream_url, headers=headers,
                                       json=payload)
        resp = await client.send(req, stream=True)
        try:
            content = await resp.aread()
            return resp.status_code, dict(resp.headers), content, payload, upstream_url
        finally:
            await resp.aclose()

    async def generate(self, config: dict) -> AsyncIterator[Event]:
        config = resolve_channel(config)
        base_url = (config.get("base_url") or RAWCHAT_BASE_URL).rstrip("/")
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config")

        transport = config.get("transport") or "sse"
        is_codex = bool(config.get("oauth_provider"))
        use_ws = is_codex and transport in ("websocket", "auto")
        if use_ws and transport == "auto" and self.session and is_ws_fallback(self.session):
            # session 级降级：该 session WS 已失败 → 直接走 SSE
            logger.info("Codex WS 已降级（session=%s），走 SSE", self.session)
            use_ws = False
        if use_ws:
            async for ev in self._generate_ws(config, base_url, model_name):
                yield ev
            return
        async for ev in self._generate_sse(config, base_url, model_name):
            yield ev

    # ---- SSE 路径（P3 起经 SSETransport，行为与历史一致）----

    async def _generate_sse(self, config: dict, base_url: str, model_name: str) -> AsyncIterator[Event]:
        api_key = config.get("api_key") or RAWCHAT_API_KEY
        payload = await _build_payload(config, model_name, self.messages, self.tools, self.tool_choice,
                                       session=self.session)

        upstream_path = config.get("path") or "/responses"
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path
        upstream_url = f"{base_url}{upstream_path}"
        headers = {"Content-Type": "application/json"}
        zstd_body: bytes | None = None
        if config.get("oauth_provider"):
            # Codex 等 OAuth 订阅上游（PROP-081/084）：CredentialProvider 动态取认证头（过期自动刷新）
            provider = build_credential_provider(config)
            headers.update(provider.auth_headers(config))
            headers["OpenAI-Beta"] = "responses=experimental"
            headers["Accept"] = "text/event-stream"
            headers["User-Agent"] = _pi_user_agent()
            headers["Accept-Encoding"] = "gzip, deflate"  # 对齐 Pi/Node fetch（httpx 默认会多 br/zstd）
            if self.session:
                # Pi 实测（劫持）：SSE session-id/x-client-request-id = session id 原值
                headers["session-id"] = self.session
                headers["x-client-request-id"] = self.session
            # 复刻 Pi REQUEST_COMPRESSION_ZSTD_LEVEL=3：请求体 zstd 压缩（use_zstd 通道位）
            if config.get("use_zstd"):
                try:
                    import zstandard
                except ModuleNotFoundError:
                    logger.warning("zstandard 未安装，Codex Responses 请求回退为未压缩 JSON")
                else:
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    zstd_body = zstandard.ZstdCompressor(level=3).compress(raw)
                    headers["Content-Encoding"] = "zstd"
        else:
            headers["Authorization"] = f"Bearer {api_key}"

        ttft_timeout = float(config.get("ttft_timeout") or _TTFT_TIMEOUT)
        # ⚠️ Pi 对 Codex 无 TTFT 重试（fetch 单次超时即错）；我们默认 8 次重试会在
        # 首事件慢/凭证失效时连发多个请求，正是风控 revoke 诱因之一（PROP-084 实测教训）。
        # Codex 路径默认无重试（对齐 Pi），failover 兜底；其它协议保持历史行为。
        if config.get("oauth_provider") and config.get("ttft_retries") is None:
            ttft_retries = 0
        else:
            ttft_retries = int(config.get("ttft_retries") or _TTFT_RETRIES)

        async def _run_once() -> AsyncIterator[Event]:
            """单次上游请求：建连 → 读流（TTFT 由本层 wrap 首事件）。P3 起经 SSETransport。"""
            _proxy = config.get("proxy")
            if _proxy == "":
                _proxy = None  # ""=直连（resolve_channel 保留）；None 或缺省=保持历史默认直连
            # Codex 对齐 Pi 无建连重试（fetch 单次）；其它协议保持网关默认重试
            transport = SSETransport(proxy=_proxy,
                                     connect_retries=0 if config.get("oauth_provider") else 2)
            try:
                chunks = _iter_responses_events(
                    transport.stream(upstream_url, headers, payload, body=zstd_body),
                    config=config, model_name=model_name, upstream_url=upstream_url, payload=payload)
                got_first = {"ok": False}
                try:
                    while True:
                        try:
                            if not got_first["ok"]:
                                item = await asyncio.wait_for(anext(chunks), timeout=ttft_timeout)
                            else:
                                item = await anext(chunks)
                        except StopAsyncIteration:
                            break
                        got_first["ok"] = True
                        yield item
                except TimeoutError:
                    await chunks.aclose()
                    raise TTFTTimeoutError(f"上游 {ttft_timeout:g}s 内未收到首个输出事件")
            except UpstreamHTTPError as e:
                err = f"OpenAIResponses API error ({e.status}): {e.body[:500]}"
                logger.error(err)
                stream_log("openai-responses", config, model_name, upstream_url, payload,
                           status_code=e.status, raw_events=[{"raw": e.body[:2000]}],
                           error_message=err)
                yield Event(EventKind.UPSTREAM_ERROR, err, None, {"phase": "before_emit"})
                return
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError,
                    httpx.RemoteProtocolError):
                # 建连失败（SSETransport 重试耗尽）→ 保持原行为冒出（gen 记录 error）
                raise

        ttft_attempt = 0
        try:
            while True:
                try:
                    async for item in _run_once():
                        yield item
                    break
                except TTFTTimeoutError as e:
                    ttft_attempt += 1
                    if ttft_attempt > ttft_retries:
                        logger.warning("OpenAIResponses TTFT 超时重试 %s 次后仍无首字符: %s", ttft_retries, e)
                        yield Event(EventKind.UPSTREAM_ERROR, f"上游 Responses 请求失败：{e}", None,
                                    {"phase": "before_emit"})
                        stream_log("openai-responses", config, model_name, upstream_url, payload,
                                   status_code=500, error_message=str(e))
                        return
                    logger.warning("OpenAIResponses TTFT 超时，取消旧请求重新发起（%s/%s）: %s",
                                   ttft_attempt, ttft_retries, e)
                    stream_log("openai-responses", config, model_name, upstream_url, payload,
                               status_code=500, error_message=f"TTFT 超时重试 {ttft_attempt}/{ttft_retries}: {e}")
        except (httpx.HTTPError, OSError, UpstreamResponsesError) as e:
            logger.warning("OpenAIResponses 流式响应中断: %s", e)
            yield Event(EventKind.UPSTREAM_ERROR, f"上游 Responses 请求失败：{e}", None,
                        {"phase": "before_emit"})
            stream_log("openai-responses", config, model_name, upstream_url, payload,
                       status_code=500, error_message=str(e))

# ---- WS 路径（PROP-082/084：连接池 + 增量续聊 + auto 降级）----

    async def _generate_ws(self, config: dict, base_url: str, model_name: str) -> AsyncIterator[Event]:
        auth_provider = build_credential_provider(config)
        auth_headers = auth_provider.auth_headers(config)
        account_id = auth_headers.get("chatgpt-account-id") or ""
        request_id = _uuid7()  # Pi 用 uuidv7（时间有序）；session-id/x-client-request-id 同值
        ws_headers = {
            **auth_headers,
            "OpenAI-Beta": "responses_websockets=2026-02-06",
            "x-client-request-id": request_id,
            "session-id": request_id,
            "User-Agent": _pi_user_agent(),
        }
        upstream_path = config.get("path") or "/codex/responses"
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path
        ws_url = (base_url.replace("https://", "wss://").replace("http://", "ws://") + upstream_path)
        payload = await _build_payload(config, model_name, self.messages, self.tools, self.tool_choice,
                                       session=self.session)
        _proxy = config.get("proxy")
        if _proxy == "":
            _proxy = None

        transport = config.get("transport") or "auto"
        ttft_timeout = float(config.get("ttft_timeout") or _TTFT_TIMEOUT)

        def _connect_fail_event(err: Exception) -> Event:
            """WS 建连失败统一事件（401 恢复失败也走此；auto 记 session 降级）。"""
            logger.warning("Codex WS 建连失败（%s）: %s", self.session, err)
            if transport == "auto":
                record_ws_fallback(self.session)
                WS_STATS["fallbacks"] += 1
            return Event(EventKind.UPSTREAM_ERROR, f"Codex WebSocket 建连失败：{err}", None,
                         {"phase": "before_emit"})

        try:
            conn, _reused = await WS_POOL.acquire(ws_url, ws_headers, self.session, account_id, _proxy)
        except Exception as e:  # noqa: BLE001
            # 服务端 401 token_expired（如套餐变更吊销旧 access）：本地 expires 可能未到、进程缓存
            # 仍持旧 token。自动 force_refresh 覆盖缓存后重试一次；refresh 失败/不支持或重试仍败才报错。
            refreshed = ""
            if _is_ws_401(e):
                try:
                    refreshed = auth_provider.force_refresh()
                except Exception as fe:  # noqa: BLE001
                    logger.warning("Codex WS 401 强制刷新失败（%s）: %s", self.session, fe)
            if refreshed:
                logger.warning("Codex WS 401 token_expired → 强制刷新凭证后重试一次（%s）", self.session)
                new_auth = auth_provider.auth_headers(config)
                ws_headers.update({k: v for k, v in new_auth.items()
                                   if k in ("Authorization", "chatgpt-account-id")})
                account_id = new_auth.get("chatgpt-account-id") or account_id
                try:
                    conn, _reused = await WS_POOL.acquire(ws_url, ws_headers, self.session, account_id, _proxy)
                except Exception as e2:  # noqa: BLE001
                    yield _connect_fail_event(e2)
                    return
            else:
                yield _connect_fail_event(e)
                return

        keep = True
        released = {"v": False}

        def _do_release(_keep: bool) -> None:
            """幂等 release：避免 async gen 在消费端 break 后 finally 延迟导致连接 busy 残留。"""
            if released["v"]:
                return
            released["v"] = True
            WS_POOL.release(self.session, account_id, conn, keep=_keep)

        try:
            send_body = _build_cached_body(conn, payload) if self.session else payload
            logger.info("Codex WS [%s] reuse=%s cont_before=%s prev=%s", self.session,
                        _reused, bool(conn.continuation), bool(send_body.get("previous_response_id")))
            WS_STATS["requests"] += 1
            if send_body.get("previous_response_id"):
                WS_STATS["delta_requests"] += 1
            else:
                WS_STATS["full_requests"] += 1
            if _reused:
                WS_STATS["connections_reused"] += 1
            else:
                WS_STATS["connections_created"] += 1
            await conn.socket.send(json.dumps({"type": "response.create", **send_body}))

            chunks = aiter_ws_json(conn.socket, idle_timeout=_WS_IDLE_TIMEOUT)
            it = _iter_responses_events(chunks, config=config, model_name=model_name,
                                        upstream_url=ws_url, payload=payload)
            got_first = {"ok": False}
            text_parts: list = []
            tool_calls: list = []
            reasoning_parts: list = []
            gen_id = ""
            try:
                while True:
                    try:
                        if not got_first["ok"]:
                            ev = await asyncio.wait_for(anext(it), timeout=ttft_timeout)
                        else:
                            ev = await anext(it)
                    except StopAsyncIteration:
                        break
                    got_first["ok"] = True
                    # 收集增量续聊所需信息（text/tool_calls/reasoning/generation_id）
                    if ev.kind is EventKind.TEXT_DELTA and ev.payload:
                        text_parts.append(str(ev.payload))
                    elif ev.kind is EventKind.TOOL_CALL_END and ev.payload:
                        tool_calls.append(ev.payload)
                    elif ev.kind is EventKind.REASONING_DELTA and ev.payload:
                        reasoning_parts.append(str(ev.payload))
                    elif ev.kind is EventKind.GENERATION_ID and ev.payload:
                        gen_id = str(ev.payload)
                    if ev.kind is EventKind.DONE:
                        # ⚠️ 消费端可能在 DONE 后 break，async gen 停在 yield 处、finally
                        # 延迟执行（连接 busy 残留）。故 continuation 更新与 release 都必须在
                        # yield DONE 之前完成（幂等 release，finally 兜底）。
                        if self.session and gen_id:
                            conn.continuation = {
                                "last_request_body": payload,
                                "last_response_id": gen_id,
                                "last_response_items": _output_to_input_items(
                                    "".join(text_parts), tool_calls, "".join(reasoning_parts)),
                            }
                        _do_release(True)
                    yield ev
            except TimeoutError:
                await it.aclose()
                raise TTFTTimeoutError(f"Codex WS {ttft_timeout:g}s 内未收到首个输出事件")
        except Exception as e:  # noqa: BLE001
            if conn.continuation:
                conn.continuation = None  # 失败 → 下一轮回退全量（复刻 Pi）
            keep = False
            if transport == "auto":
                record_ws_fallback(self.session)
                WS_STATS["fallbacks"] += 1
            logger.warning("Codex WS 流失败（%s）: %s", self.session, e)
            yield Event(EventKind.UPSTREAM_ERROR, f"Codex WebSocket 请求失败：{e}", None,
                        {"phase": "before_emit"})
        finally:
            _do_release(keep)


# 兼容别名（PROP-070）
OpenAIResponsesProvider = OpenAIResponsesProtocol
