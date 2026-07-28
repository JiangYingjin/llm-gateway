"""火山引擎方舟（豆包）提供者实现

使用 requests 流式调用 Ark chat/completions，TTFT 优于 Ark SDK（实测直连 ~300 ms vs SDK 数秒）。
"""

import json
import logging
import requests
from typing import Iterator, Tuple
from ..config import (
    ARK_API_KEY,
    ARK_BASE_URL,
    USD_TO_CNY_EXCHANGE_RATE,
)
from ..messages import build_openai_compatible_messages, build_ark_responses_input
from ..logging.stream_log import write_async as write_raw_stream_log
from ._provider_base import error_yield, stream_log, try_error_body, CHUNK_CONTENT, CHUNK_REASONING
from .._redis import rd

logger = logging.getLogger(__name__)


class ArkProvider:
    """火山引擎方舟（豆包）API 提供者（requests 流式，低 TTFT）"""

    def __init__(self, messages: list, tools: list, tool_choice: str):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice

    def generate(self, config: dict) -> Iterator[Tuple[str, str, dict]]:
        """requests 流式生成，首包延迟低。"""
        headers = {
            "Authorization": f"Bearer {ARK_API_KEY}",
            "Content-Type": "application/json",
        }
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config for Ark")

        payload = {
            "model": model_name,
            "messages": build_openai_compatible_messages(self.messages),
            "stream": True,
        }
        if "max_output_tokens" in config:
            payload["max_output_tokens"] = config["max_output_tokens"]
        if "temperature" in config:
            payload["temperature"] = config["temperature"]

        def _usage_from_chunk(c: dict | None) -> dict:
            if not c:
                return {}
            _u = c.get("usage") or {}
            in_toks = int(_u.get("prompt_tokens") or 0)
            out_toks = int(_u.get("completion_tokens") or 0)
            usage = {"prompt_tokens": in_toks, "completion_tokens": out_toks}
            if config.get("pricing"):
                cb = config["pricing"](in_toks, out_toks)
                usage["cost_breakdown"] = cb
                rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
                total_cny = cb["total_usd"] * rate
                usage["cost"] = total_cny
                usage["cost_details"] = {
                    "upstream_inference_cost": cb["total_usd"],
                    "upstream_inference_prompt_cost": cb["input_usd"],
                    "upstream_inference_completions_cost": cb["completion_usd"],
                    "upstream_inference_cost_cny": total_cny,
                }
            return usage

        # ？？ 触发时用 Responses API + 原生 search，避免 Chat API 的 function 格式导致 content 为空
        if config.get("use_web_search"):
            yield from self._generate_responses_web_search(
                config, headers, model_name, _usage_from_chunk
            )
            return

        # 非联网：Chat API，可选 reasoning/thinking
        if config.get("reasoning"):
            payload["reasoning"] = config["reasoning"]
        if config.get("thinking"):
            payload["thinking"] = config["thinking"]

        resp = requests.post(
            f"{ARK_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=(10, 900),
            proxies={"http": None, "https": None},
        )

        if resp.status_code != 200:
            error_msg = error_yield(
                "Ark", resp, config, model_name, f"{ARK_BASE_URL}/chat/completions",
                payload,
            )
            yield error_msg, "content", {}
            return

        upstream_url = f"{ARK_BASE_URL}/chat/completions"
        last_chunk = None
        raw_events = []
        try:
            for line_bytes in resp.iter_lines():
                if line_bytes:
                    decoded_line = line_bytes.decode("utf-8", errors="replace")
                    if decoded_line.startswith("data: "):
                        data_json_str = decoded_line[len("data: ") :].strip()
                        if data_json_str == "[DONE]":
                            stream_log(
                                "ark", config, model_name, upstream_url, payload,
                                raw_events=raw_events, stream_type="chat",
                            )
                            yield "", CHUNK_CONTENT, _usage_from_chunk(last_chunk)
                            return
                        if not data_json_str:
                            continue
                        _chunk = json.loads(data_json_str)
                        raw_events.append(_chunk)
                        last_chunk = _chunk
                        usage = _usage_from_chunk(_chunk)
                        delta = _chunk.get("choices", [{}])[0].get("delta", {})
                        if delta.get("reasoning_content"):
                            yield delta["reasoning_content"], CHUNK_REASONING, usage
                        if delta.get("content"):
                            yield delta["content"], CHUNK_CONTENT, usage
        except (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.ReadTimeout,
        ) as e:
            logger.warning("Ark 流式响应被远程中断: %s", e)
            stream_log(
                "ark", config, model_name, upstream_url, payload,
                raw_events=raw_events, error_message=str(e), stream_type="chat",
            )
            yield "流式响应被远程中断，请重试。", "content", _usage_from_chunk(last_chunk)

    def _generate_responses_web_search(
        self,
        config: dict,
        headers: dict,
        model_name: str,
        _usage_from_chunk,
    ) -> Iterator[Tuple[str, str, dict]]:
        """联网搜索：调用 Responses API，解析 reasoning_summary_text.delta、output_text.delta、response.completed 的 usage。"""
        input_list = build_ark_responses_input(
            build_openai_compatible_messages(self.messages)
        )
        payload = {
            "model": model_name,
            "input": input_list,
            "stream": True,
            "tools": [
                {"type": "web_search", "sources": ["search_engine"]},
            ],
        }
        if "max_output_tokens" in config:
            payload["max_output_tokens"] = config["max_output_tokens"]
        if "temperature" in config:
            payload["temperature"] = config["temperature"]

        resp = requests.post(
            f"{ARK_BASE_URL}/responses",
            headers=headers,
            json=payload,
            stream=True,
            timeout=(10, 900),
            proxies={"http": None, "https": None},
        )

        if resp.status_code != 200:
            error_msg = error_yield(
                "Ark Responses", resp, config, model_name,
                f"{ARK_BASE_URL}/responses", payload,
            )
            yield error_msg, "content", {}
            return

        upstream_url = f"{ARK_BASE_URL}/responses"
        last_usage = {}
        raw_events = []
        try:
            for line_bytes in resp.iter_lines():
                if not line_bytes:
                    continue
                decoded_line = line_bytes.decode("utf-8", errors="replace")
                if not decoded_line.startswith("data: "):
                    continue
                data_json_str = decoded_line[len("data: ") :].strip()
                if not data_json_str:
                    continue
                try:
                    event = json.loads(data_json_str)
                except json.JSONDecodeError:
                    continue
                raw_events.append(event)
                ev_type = event.get("type") or ""
                if ev_type == "response.reasoning_summary_text.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        yield delta, CHUNK_REASONING, last_usage
                elif ev_type == "response.output_text.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        yield delta, CHUNK_CONTENT, last_usage
                elif ev_type == "response.completed":
                    # usage 在 response.usage，字段为 input_tokens / output_tokens
                    resp_body = event.get("response") or {}
                    _u = resp_body.get("usage") or {}
                    if _u:
                        last_usage = _usage_from_chunk(
                            {
                                "usage": {
                                    "prompt_tokens": int(_u.get("input_tokens") or 0),
                                    "completion_tokens": int(
                                        _u.get("output_tokens") or 0
                                    ),
                                }
                            }
                        )
            stream_log(
                "ark", config, model_name, upstream_url, payload,
                raw_events=raw_events, stream_type="responses",
            )
            yield "", CHUNK_CONTENT, last_usage
        except (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.ReadTimeout,
        ) as e:
            logger.warning("Ark Responses 流式被远程中断: %s", e)
            stream_log(
                "ark", config, model_name, upstream_url, payload,
                raw_events=raw_events, error_message=str(e), stream_type="responses",
            )
            yield "流式响应被远程中断，请重试。", CHUNK_CONTENT, last_usage
