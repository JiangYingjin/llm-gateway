import json, logging, queue, requests, threading
from typing import Any, Dict, Iterator, Tuple
from ..settings import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_REFERER, OPENROUTER_TITLE, CLASH_PROXY_URL
from ..messages import build_openai_compatible_messages, strip_openai_tools_for_gemini_compat
from ..logging.stream_log import write_async as write_raw_stream_log
from .openai_chat_stream import usage_from_chunk, parse_delta_chunks, emit_done_tool_calls
from .base import error_yield, stream_log, iter_sse_json, CHUNK_GENERATION_ID, CHUNK_UPSTREAM_ERROR
from .channel import resolve_channel

logger = logging.getLogger(__name__)


def _label(config: dict) -> str:
    """上报/日志用的上游标识：优先具体上游 id，否则回落通用协议名。"""
    return config.get("_provider_label") or "openai-chat-completions"


class OpenAIChatProtocol:
    """OpenAI Chat Completions 协议（PROP-070）：构造 payload + 解析 SSE + 产出 CHUNK。

    通道（base_url/api_key/proxy）由 channel 层（channel.py resolve_channel）解析后
    注入 config；协议本身不内置默认通道（保留 or OPENROUTER_BASE_URL 作为安全网兜底）。
    """

    def __init__(self, messages: list, tools: list, tool_choice: str, attribution_headers: dict | None = None):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self._attribution_headers = attribution_headers or {}

    def generate(self, config: dict) -> Iterator[Tuple[str, str, dict]]:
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
            proxies = {}
        elif _proxy:
            proxies = {"http": _proxy, "https": _proxy}
        else:
            proxies = {"http": CLASH_PROXY_URL, "https": CLASH_PROXY_URL}
        resp = requests.post(upstream_url, headers=headers, json=payload, stream=True, timeout=(10, 900), proxies=proxies)

        if resp.status_code != 200:
            err = error_yield(_label(config), resp, config, model_name, upstream_url, payload)
            yield err, CHUNK_UPSTREAM_ERROR, {}
            return

        tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        last_chunk: dict | None = None
        raw_events: list[Any] = []
        _generation_id = ""

        def _write_log(err_msg: str = "") -> None:
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       status_code=resp.status_code, raw_events=raw_events, error_message=err_msg)

        context = config.get("_stream_cancel_context")
        if context is not None:
            _sentinel = object()
            _queue: queue.Queue = queue.Queue(maxsize=128)

            def _producer() -> None:
                nonlocal last_chunk, _generation_id
                context["resp"] = resp

                def emit(v: Any, t: str, u: dict) -> None:
                    _queue.put((v, t, u))

                try:
                    for chunk in iter_sse_json(resp, cancel_check=lambda: context["cancel"].is_set(),
                                                on_chunk=lambda c: raw_events.append(c)):
                        if not _generation_id:
                            _generation_id = chunk.get("id", "")
                        last_chunk = chunk
                        usage = usage_from_chunk(chunk, config)
                        choices = chunk.get("choices") or []
                        if choices:
                            parse_delta_chunks(choices[0].get("delta") or {}, tool_calls_accumulator, usage, emit)
                except Exception as e:
                    if not context["cancel"].is_set():
                        logger.warning("%s 流式响应异常: %s", _label(config), e)
                        usage = usage_from_chunk(last_chunk, config)
                        try:
                            emit("流式响应被远程中断，请重试。", "content", usage)
                        except Exception:
                            pass
                        _write_log(str(e))
                else:
                    usage = usage_from_chunk(last_chunk, config)
                    emit_done_tool_calls(tool_calls_accumulator, last_chunk, usage, emit)
                    if _generation_id:
                        emit(_generation_id, CHUNK_GENERATION_ID, usage)
                    emit("", "content", usage)
                    _write_log()
                finally:
                    try:
                        _queue.put(_sentinel)
                    except Exception:
                        pass

            th = threading.Thread(target=_producer, daemon=True)
            th.start()
            while True:
                item = _queue.get()
                if item is _sentinel:
                    return
                yield item
        else:
            try:
                for chunk in iter_sse_json(resp):
                    if not _generation_id:
                        _generation_id = chunk.get("id", "")
                    raw_events.append(chunk)
                    last_chunk = chunk
                    usage = usage_from_chunk(chunk, config)
                    choices = chunk.get("choices") or []
                    if choices:
                        collected: list = []
                        parse_delta_chunks(choices[0].get("delta") or {}, tool_calls_accumulator, usage,
                                           lambda v, t, u: collected.append((v, t, u)))
                        yield from collected
            except Exception as e:
                logger.warning("%s 流式响应异常: %s", _label(config), e)
                usage = usage_from_chunk(last_chunk, config)
                yield "流式响应被远程中断，请重试。", "content", usage
                _write_log(str(e))
            else:
                usage = usage_from_chunk(last_chunk, config)
                done: list = []
                emit_done_tool_calls(tool_calls_accumulator, last_chunk, usage,
                                     lambda v, t, u: done.append((v, t, u)))
                yield from done
                if _generation_id:
                    yield _generation_id, CHUNK_GENERATION_ID, usage
                yield "", "content", usage
                _write_log()


# 兼容别名（PROP-070）：旧类名保留，避免破坏既有引用
OpenAIChatCompletionsProvider = OpenAIChatProtocol
