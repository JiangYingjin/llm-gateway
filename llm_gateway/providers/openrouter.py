"""OpenRouter 提供者实现

与 Gemini 对齐：OpenRouter 流式返回的 tool_calls 是 OpenAI 风格的按 index 分片 delta，
需在内存中按 index 累积成完整 tool_call 再 yield，这样 core 的 tool_calls_list 与 Mongo
日志、非流式返回格式一致，且与 Gemini 行为一致。
"""

import json
import logging
import queue
import requests
import threading
from typing import Any, Dict, Iterator, Tuple
from ..config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_REFERER,
    OPENROUTER_TITLE,
)
from ..messages import (
    build_openai_compatible_messages,
    strip_openai_tools_for_gemini_compat,
)
from ..logging.stream_log import write_async as write_raw_stream_log
from .openrouter_stream import usage_from_chunk, parse_delta_chunks, emit_done_tool_calls
from ._provider_base import error_yield, stream_log, iter_sse_json, StreamInterrupted, CHUNK_GENERATION_ID

logger = logging.getLogger(__name__)


class OpenRouterProvider:
    """OpenRouter API 提供者"""

    def __init__(self, messages: list, tools: list, tool_choice: str, attribution_headers: dict | None = None):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self._attribution_headers = attribution_headers or {}

    def generate(self, config: dict) -> Iterator[Tuple[str, str, dict]]:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": OPENROUTER_REFERER,
            "X-OpenRouter-Title": OPENROUTER_TITLE,
        }
        headers.update(self._attribution_headers)
        model_name = config.get("openrouter_model_name") or config.get("model_name")
        if not model_name:
            raise ValueError("model_name or openrouter_model_name is required in config")

        messages_to_send = list(self.messages)
        payload = {
            "model": model_name,
            "messages": build_openai_compatible_messages(messages_to_send),
            "stream": True,
        }
        if "max_tokens" in config:
            payload["max_tokens"] = config["max_tokens"]
        if "temperature" in config:
            payload["temperature"] = config["temperature"]
        logger.debug(
            "OpenRouter request: model=%s, temperature=%s, max_tokens=%s, payload=%s",
            model_name,
            config.get("temperature", "NOT SET"),
            config.get("max_tokens", "NOT SET"),
            payload,
        )
        if self.tools:
            payload["tools"] = strip_openai_tools_for_gemini_compat(self.tools)
        if self.tool_choice and self.tool_choice != "auto":
            payload["tool_choice"] = self.tool_choice
        reasoning_config = config.get("reasoning", {})
        if reasoning_config:
            payload["reasoning"] = reasoning_config
        modalities = config.get("modalities")
        if modalities:
            payload["modalities"] = modalities
            payload["service_tier"] = "flex"
        extra_body = config.get("extra_body", {})
        if extra_body:
            payload.update(extra_body)

        upstream_url = f"{OPENROUTER_BASE_URL}/chat/completions"
        resp = requests.post(
            upstream_url, headers=headers, json=payload, stream=True, timeout=(10, 900),
        )

        if resp.status_code != 200:
            error_msg = error_yield(
                "OpenRouter", resp, config, model_name, upstream_url, payload,
            )
            yield error_msg, "content", {}
            return

        tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        last_chunk: dict | None = None
        raw_events: list[Any] = []
        _generation_id = ""

        def _write_stream_log(error_message: str = "") -> None:
            stream_log(
                "openrouter", config, model_name, upstream_url, payload,
                status_code=resp.status_code, raw_events=raw_events,
                error_message=error_message,
            )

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
                    for line_bytes in resp.iter_lines():
                        if context["cancel"].is_set():
                            try:
                                resp.close()
                            except Exception:
                                pass
                            break
                        if not line_bytes:
                            continue
                        decoded = line_bytes.decode("utf-8", errors="replace")
                        if not decoded.startswith("data: "):
                            continue
                        data = decoded[len("data: "):].strip()
                        if data == "[DONE]":
                            usage = usage_from_chunk(last_chunk, config)
                            emit_done_tool_calls(tool_calls_accumulator, last_chunk, usage, emit)
                            if _generation_id:
                                emit(_generation_id, CHUNK_GENERATION_ID, usage)
                            emit("", "content", usage)
                            _write_stream_log()
                            break
                        if not data:
                            continue
                        chunk = json.loads(data)
                        if not _generation_id:
                            _generation_id = chunk.get("id", "")
                        raw_events.append(chunk)
                        last_chunk = chunk
                        usage = usage_from_chunk(chunk, config)
                        choices = chunk.get("choices") or []
                        if choices:
                            parse_delta_chunks(choices[0].get("delta") or {}, tool_calls_accumulator, usage, emit)
                except (
                    requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ReadTimeout,
                    AttributeError,
                    OSError,
                ) as e:
                    if not context["cancel"].is_set():
                        logger.warning("OpenRouter 流式响应被远程中断: %s", e)
                        usage = usage_from_chunk(last_chunk, config)
                        try:
                            emit("流式响应被远程中断，请重试。", "content", usage)
                        except Exception:
                            pass
                        _write_stream_log(str(e))
                finally:
                    try:
                        _queue.put(_sentinel)
                    except Exception:
                        pass

            th = threading.Thread(target=_producer, daemon=True)
            th.start()
            while True:
                chunk_item = _queue.get()
                if chunk_item is _sentinel:
                    return
                yield chunk_item
        else:
            try:
                for line_bytes in resp.iter_lines():
                    if not line_bytes:
                        continue
                    decoded_line = line_bytes.decode("utf-8", errors="replace")
                    if not decoded_line.startswith("data: "):
                        continue
                    data_json_str = decoded_line[len("data: "):].strip()
                    if data_json_str == "[DONE]":
                        usage = usage_from_chunk(last_chunk, config)
                        emit_done_tool_calls(tool_calls_accumulator, last_chunk, usage, lambda v, t, u: None)
                        if _generation_id:
                            yield _generation_id, CHUNK_GENERATION_ID, usage
                        yield "", "content", usage
                        _write_stream_log()
                        return
                    if not data_json_str:
                        continue
                    chunk = json.loads(data_json_str)
                    if not _generation_id:
                        _generation_id = chunk.get("id", "")
                    raw_events.append(chunk)
                    last_chunk = chunk
                    usage = usage_from_chunk(chunk, config)
                    choices = chunk.get("choices") or []
                    if choices:
                        collected: list = []
                        parse_delta_chunks(choices[0].get("delta") or {}, tool_calls_accumulator, usage, lambda v, t, u: collected.append((v, t, u)))
                        yield from collected
            except (
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout,
            ) as e:
                logger.warning("OpenRouter 流式响应被远程中断: %s", e)
                usage = usage_from_chunk(last_chunk, config)
                yield "流式响应被远程中断，请重试。", "content", usage
                _write_stream_log(str(e))
