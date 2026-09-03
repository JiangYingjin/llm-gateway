import asyncio, json, logging
from typing import Any, AsyncIterator, Dict, Tuple
import httpx
from ..settings import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_REFERER, OPENROUTER_TITLE, CLASH_PROXY_URL
from ..messages import build_openai_compatible_messages, strip_openai_tools_for_gemini_compat
from ..logging.stream_log import write_async as write_raw_stream_log
from ..http_client import get_client
from .openai_chat_stream import usage_from_chunk, parse_delta_chunks, emit_done_tool_calls
from ..events import Event, EventKind, chunk_to_event
from .base import stream_log, aiter_sse_json
from .channel import resolve_channel

logger = logging.getLogger(__name__)

_UPSTREAM_CONNECT_RETRIES = 2
_UPSTREAM_RETRY_BACKOFF = 0.5
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)


def _label(config: dict) -> str:
    """上报/日志用的上游标识：优先具体上游 id，否则回落通用协议名。"""
    return config.get("_provider_label") or "openai-chat-completions"


class OpenAIChatProtocol:
    """OpenAI Chat Completions 协议（PROP-070）：构造 payload + 解析 SSE + 产出 CHUNK。

    通道（base_url/api_key/proxy）由 channel 层（channel.py resolve_channel）解析后
    注入 config；协议本身不内置默认通道（保留 or OPENROUTER_BASE_URL 作为安全网兜底）。

    原生异步：httpx.AsyncClient 流式，async 生成器直接 yield；客户端断开 / TTFT
    超时经 task 取消 → AsyncClient aclose 干净关流，无需 queue + thread 桥接。
    """

    def __init__(self, messages: list, tools: list, tool_choice: str, attribution_headers: dict | None = None):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self._attribution_headers = attribution_headers or {}

    async def generate(self, config: dict) -> AsyncIterator[Tuple[str, str, dict]]:
        config = resolve_channel(config)   # PROP-070: 解析显式 channel（dict/注册表）并入
        base_url = (config.get("base_url") or OPENROUTER_BASE_URL).rstrip("/")
        api_key = config.get("api_key") or OPENROUTER_API_KEY
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        _ch_headers = config.get("_channel_headers")
        if _ch_headers:
            headers.update(_ch_headers)
        if base_url == OPENROUTER_BASE_URL:
            headers["HTTP-Referer"] = OPENROUTER_REFERER
            headers["X-OpenRouter-Title"] = OPENROUTER_TITLE
        headers.update(self._attribution_headers)
        model_name = config.get("openrouter_model_name") or config.get("model_name")
        if not model_name:
            raise ValueError("model_name or openrouter_model_name is required in config")

        messages_to_send = list(self.messages)
        payload = {"model": model_name, "messages": build_openai_compatible_messages(messages_to_send), "stream": True,
                   "stream_options": {"include_usage": True}}
        for k in ("max_tokens", "temperature", "reasoning", "modalities", "stop", "extra_body"):
            v = config.get(k)
            if v:
                payload[k] = v
        # 关闭推理（:none 变体）按上游做参数归一化：方舟 coding/plan 只认 thinking 不认 reasoning
        # （reasoning.enabled=false / effort=none 对方舟均无效，实测 2026-09-01）；openrouter/opencode
        # 等其余上游认 reasoning，保持原样发送。仅当「明确关闭推理 + 方舟通道」时追加，现有模型零影响。
        reasoning_cfg = config.get("reasoning")
        disable_thinking = bool(reasoning_cfg) and (
            reasoning_cfg.get("enabled") is False
            or str(reasoning_cfg.get("effort", "")).lower() == "none"
        )
        if disable_thinking and "volces.com" in (config.get("base_url") or ""):
            payload["thinking"] = {"type": "disabled"}
        if config.get("modalities"):
            payload["service_tier"] = "flex"
        if self.tools:
            if config.get("tools_mode") == "gemini":
                payload["tools"] = strip_openai_tools_for_gemini_compat(self.tools)
            else:
                payload["tools"] = self.tools
        if self.tool_choice and self.tool_choice != "auto":
            payload["tool_choice"] = self.tool_choice
        extra_body = config.get("extra_body", {})
        if extra_body:
            payload.update(extra_body)

        upstream_url = f"{base_url}/chat/completions"
        _proxy = config.get("proxy")
        if _proxy == "":
            proxy = None
        elif _proxy:
            proxy = _proxy
        else:
            proxy = CLASH_PROXY_URL

        client = get_client(proxy)
        for attempt in range(_UPSTREAM_CONNECT_RETRIES + 1):
            try:
                request = client.build_request("POST", upstream_url, headers=headers, json=payload,
                                               timeout=_UPSTREAM_TIMEOUT)
                resp = await client.send(request, stream=True)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError) as e:
                if attempt >= _UPSTREAM_CONNECT_RETRIES:
                    raise
                logger.warning("%s 上游连接失败，第 %s/%s 次重试: %s", _label(config), attempt + 1,
                               _UPSTREAM_CONNECT_RETRIES, e)
                await asyncio.sleep(_UPSTREAM_RETRY_BACKOFF * (2 ** attempt))

        if resp.status_code != 200:
            body = (await resp.aread()).decode(errors="replace")
            err_msg = f"{_label(config)} API error ({resp.status_code}): "
            try:
                err_obj = json.loads(body)
                err_msg += json.dumps(err_obj, ensure_ascii=False)
            except Exception:
                err_msg += body[:500]
            logger.error("%s", err_msg)
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       status_code=resp.status_code, raw_events=[{"raw": body[:2000]}],
                       error_message=err_msg)
            yield Event(EventKind.UPSTREAM_ERROR, err_msg, None, {"phase": "before_emit"})
            return

        tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        last_chunk: dict | None = None
        raw_events: list[Any] = []
        _generation_id = ""

        def _write_log(err_msg: str = "") -> None:
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       status_code=resp.status_code, raw_events=raw_events, error_message=err_msg)

        try:
            async for chunk in aiter_sse_json(resp, on_chunk=lambda c: raw_events.append(c)):
                if not _generation_id:
                    _generation_id = chunk.get("id", "")
                last_chunk = chunk
                usage = usage_from_chunk(chunk, config)
                choices = chunk.get("choices") or []
                if choices:
                    collected: list = []
                    parse_delta_chunks(choices[0].get("delta") or {}, tool_calls_accumulator, usage,
                                       lambda v, t, u: collected.append((v, t, u)))
                    for v, t, u in collected:
                        yield chunk_to_event(v, t, u)
        except Exception as e:
            if isinstance(e, asyncio.CancelledError):
                raise
            logger.warning("%s 流式响应异常: %s", _label(config), e)
            usage = usage_from_chunk(last_chunk, config)
            yield Event(EventKind.TEXT_DELTA, "流式响应被远程中断，请重试。", usage)
            _write_log(str(e))
        else:
            usage = usage_from_chunk(last_chunk, config)
            done: list = []
            emit_done_tool_calls(tool_calls_accumulator, last_chunk, usage,
                                 lambda v, t, u: done.append((v, t, u)))
            for v, t, u in done:
                yield chunk_to_event(v, t, u)
            if _generation_id:
                yield Event(EventKind.GENERATION_ID, _generation_id, usage)
            yield Event(EventKind.TEXT_DELTA, "", usage)
            _write_log()


# 兼容别名（PROP-070）：旧类名保留，避免破坏既有引用
OpenAIChatCompletionsProvider = OpenAIChatProtocol
