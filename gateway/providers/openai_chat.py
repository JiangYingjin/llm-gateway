import asyncio
import logging
from typing import Any, AsyncIterator, Dict, Tuple

import httpx

from ..settings import (OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_REFERER, OPENROUTER_TITLE,
                        CLASH_PROXY_URL)
from ..messages import build_openai_compatible_messages, strip_openai_tools_for_gemini_compat, filter_openai_compatible_tools
from .openai_chat_stream import usage_from_chunk, parse_delta_chunks, emit_done_tool_calls
from ..events import Event, EventKind, chunk_to_event
from .base import stream_log, StreamInterrupted
from .transport import SSETransport, TransportRequest, UpstreamHTTPError
from .channel import resolve_channel

logger = logging.getLogger(__name__)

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

    def __init__(self, ctx):
        self.messages = ctx.messages
        self.tools = ctx.tools
        self.tool_choice = ctx.tool_choice
        self._attribution_headers = ctx.attribution_headers or {}
        self.session = ctx.session  # OpenCode Go 的 x-opencode-session：每对话稳定 ID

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
        # thinking 模式判定：reasoning 显式开启 / effort 非 none 时为真。
        # 供 build_openai_compatible_messages 为带 tool_calls 的 assistant 补 reasoning_content
        # （DeepSeek thinking 模式的必回传校验，2026-09-14 修复）。
        _rc = config.get("reasoning")
        thinking = bool(isinstance(_rc, dict) and not (
            _rc.get("enabled") is False or str(_rc.get("effort", "")).lower() == "none"
        ))
        payload = {"model": model_name, "messages": build_openai_compatible_messages(messages_to_send, thinking=thinking), "stream": True,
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
                # 过滤 web_search 等非 function 内置工具：方舟/DeepSeek/opencode 等
                # 上游不识别，透传导致 400 missing tools.function（2026-09-14 修复）
                payload["tools"] = filter_openai_compatible_tools(self.tools)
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

        # P3：传输层统一（SSETransport 建连/重试/状态检查/关流），协议只做 payload 与解析
        transport = SSETransport(proxy=proxy)
        request = TransportRequest(upstream_url, headers, payload)

        tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        last_chunk: dict | None = None
        raw_events: list[Any] = []
        _generation_id = ""

        def _write_log(err_msg: str = "", status_code: int = 200) -> None:
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       status_code=status_code, raw_events=raw_events, error_message=err_msg)

        emitted = False
        try:
            async for chunk in transport.stream(
                request, on_raw_chunk=lambda c: raw_events.append(c),
            ):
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
                        emitted = True
                        yield chunk_to_event(v, t, u)
        except UpstreamHTTPError as e:
            # HTTP 非 200（before_emit）→ UPSTREAM_ERROR，由消费端 failover
            err_msg = f"{_label(config)} API error ({e.status}): {e.body[:500]}"
            if e.retry_after:
                err_msg += f" [retry_after={e.retry_after:g}]"
            logger.error("%s", err_msg)
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       status_code=e.status, raw_events=[{"raw": e.body[:2000]}],
                       error_message=err_msg)
            yield Event(EventKind.UPSTREAM_ERROR, err_msg, None, {"phase": "before_emit"})
            return
        except StreamInterrupted as e:
            # 流中读失败（上游/代理中途断开）：base.aiter_sse_json 已包装为非 httpx 异常，
            # 必须在 httpx 元组之前单独捕获，否则会漏到兜底分支被吞成 200 文本提示
            # （2026-12-04 前 reqlog 全记 ok，监控看不到中断）。
            # 未输出 → 直接冒出，executor 自动 failover 到下一候选端点；
            # 已输出 → 保留原有「请重试」提示，再冒出由 executor 记 error。
            logger.warning("%s 流式响应异常: %s", _label(config), e)
            _write_log(str(e))
            if emitted:
                usage = usage_from_chunk(last_chunk, config)
                yield Event(EventKind.TEXT_DELTA, "流式响应被远程中断，请重试。", usage)
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError,
                httpx.RemoteProtocolError):
            # 建连失败（SSETransport 重试耗尽）→ 保持原行为冒出（gen 记录 error）
            raise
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
