"""Gemini 提供者实现"""
import base64
import json
import logging
import random
import re
import time
from typing import Callable, Iterator, Tuple
from google import genai
from google.genai import types
from google.genai.errors import ClientError

from ..config import GEMINI_API_KEY, USD_TO_CNY_EXCHANGE_RATE, VERTEXAI_CONFIG, DEBUG
from ..messages import (
    build_gemini_contents,
    convert_openai_tools_to_gemini,
    store_thought_sig_for_gemini,
)
from ..logging.stream_log import write_async as write_raw_stream_log
from .._redis import rd

logger = logging.getLogger(__name__)

_THOUGHT_SIG_PREFIX = "base64:"


def _gemini_chunk_to_dict(chunk: types.GenerateContentResponse) -> dict:
    try:
        return chunk.model_dump(mode="json")
    except Exception:
        try:
            return chunk.model_dump()
        except Exception as e:
            return {"_serialize_error": str(type(e).__name__) + ": " + str(e)}


def _thought_signature_for_client(thought_sig: bytes | str | None) -> str | None:
    if thought_sig is None:
        return None
    if isinstance(thought_sig, bytes):
        return _THOUGHT_SIG_PREFIX + base64.b64encode(thought_sig).decode("ascii")
    return None


class GeminiProvider:
    """Gemini API 提供者"""

    def __init__(self, messages: list, tools: list, prompt: str):
        self.messages = messages
        self.tools = tools
        self.prompt = prompt

    def extract_grounding_info(self, chunk: types.GenerateContentResponse) -> Tuple[list, list]:
        gm = chunk.candidates[0].grounding_metadata
        if not gm:
            return [], []
        if not gm.search_entry_point or not gm.grounding_chunks:
            return [], []
        keywords = [
            {"text": text, "url": href}
            for href, text in re.findall(
                r'<a[^>]*class="chip"[^>]*href="([^"]+)"[^>]*>([^<]+)</a>',
                gm.search_entry_point.rendered_content,
            )
        ]
        references = [
            {"title": c.web.title, "uri": c.web.uri}
            for c in gm.grounding_chunks
        ]
        return keywords, references

    def format_grounding_info(self, keywords: list, references: list) -> str:
        md = "\n\n---\n\n"
        ks = "、".join(f"[{k['text']}]({k['url']})" for k in keywords)
        rs = "、".join(f"[{r['title']}]({r['uri']})" for r in references)
        md += f"> 检索 {ks} 后依据 {rs} 回答"
        return md

    def _need_web_search(self, prompt: str) -> bool:
        p = prompt.strip()
        return p.endswith("??") or p.endswith("？？")

    # ------------------------------------------------------------------
    # 共享辅助方法
    # ------------------------------------------------------------------

    def _usage(self, chunk: types.GenerateContentResponse, pricing: Callable = None) -> dict:
        um = chunk.usage_metadata
        if not um:
            return {}
        in_toks = getattr(um, "prompt_token_count", 0) or 0
        cached = getattr(um, "cached_content_token_count", None)
        cache_read_tokens = int(cached) if cached is not None else 0
        out_toks = getattr(um, "candidates_token_count", None)
        if out_toks is None:
            total = getattr(um, "total_token_count", 0) or 0
            out_toks = max(0, total - in_toks)
        else:
            out_toks = int(out_toks)
        input_tokens = in_toks - cache_read_tokens
        usage = {
            "prompt_tokens": in_toks,
            "completion_tokens": out_toks,
            "cache_read_tokens": cache_read_tokens,
            "input_tokens": input_tokens,
        }
        if pricing:
            cb = pricing(in_toks, out_toks, cache_read_tokens)
            rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
            cache_read_usd = cb.get("cache_read_usd", 0)
            total_cny = cb["total_usd"] * rate
            usage["cost_breakdown"] = {
                **cb,
                "total_cny": total_cny,
                "input_cny": cb["input_usd"] * rate,
                "completion_cny": cb["completion_usd"] * rate,
                "cache_read_cny": cache_read_usd * rate,
            }
            usage["cost"] = total_cny
            usage["cost_details"] = {
                "upstream_inference_cost": cb["total_usd"],
                "upstream_inference_prompt_cost": cb["input_usd"],
                "upstream_inference_completions_cost": cb["completion_usd"],
                "upstream_inference_cost_cny": total_cny,
            }
        return usage

    def _stream_log(self, config: dict, model_name: str, body: dict,
                     status_code: int = 200, raw_events: list | None = None,
                     error_message: str = "") -> None:
        try:
            rid = str(config.get("_request_id") or "").strip() or None
            write_raw_stream_log(
                "gemini",
                request_id=rid,
                model=model_name,
                upstream_url="genai.generate_content_stream",
                request_body=body,
                status_code=status_code,
                raw_events=raw_events or [],
                error_message=error_message or None,
            )
        except Exception:
            pass

    def _emit_error(self, msg: str) -> Iterator[Tuple[str, str, dict]]:
        yield msg, "content", {}

    # ------------------------------------------------------------------
    # 核心：单次生成（无重试）
    # ------------------------------------------------------------------

    def _generate_once(self, config: dict, api_key: str) -> Iterator[Tuple[dict, str, dict]]:
        use_vertexai = False
        session_key = config.get("_thought_sig_session_key")
        prompt_contents = build_gemini_contents(self.messages, session_key=session_key)
        use_web_search = self._need_web_search(self.prompt)
        reasoning_config = config.get("reasoning", {})
        thinking_config = types.ThinkingConfig(
            include_thoughts=True,
        ) if reasoning_config and reasoning_config.get("enabled") else types.ThinkingConfig(
            thinking_budget=0, include_thoughts=False,
        )

        _tools = []
        if use_web_search:
            _tools.append(types.Tool(google_search=types.GoogleSearch()))
        user_tools = convert_openai_tools_to_gemini(self.tools)
        _tools.extend(user_tools)

        model_name = config.get("model_name") or ""
        if not model_name:
            raise ValueError("model_name is required in config")

        gc_params = {"tools": _tools, "thinking_config": thinking_config}
        if "max_tokens" in config:
            gc_params["max_output_tokens"] = config["max_tokens"]
        elif "max_output_tokens" in config:
            gc_params["max_output_tokens"] = config["max_output_tokens"]
        else:
            gc_params["max_output_tokens"] = 65000
        if "temperature" in config:
            gc_params["temperature"] = config["temperature"]

        request_body = {
            "model": model_name,
            "max_output_tokens": gc_params.get("max_output_tokens"),
            "temperature": gc_params.get("temperature"),
        }
        raw_events = []

        if use_vertexai:
            client = genai.Client(**VERTEXAI_CONFIG)
        else:
            client = genai.Client(api_key=api_key)

        stream_gen = client.models.generate_content_stream(
            model=model_name,
            contents=prompt_contents,
            config=types.GenerateContentConfig(**gc_params),
        )

        tool_calls_accumulator = {}
        tool_call_index = 0
        last_chunk = None
        for chunk_idx, chunk in enumerate(stream_gen):
            if DEBUG:
                print(f"[ChatCompletions] chunk: {chunk}")
            last_chunk = chunk
            raw_events.append(_gemini_chunk_to_dict(chunk))
            if not chunk.candidates:
                continue
            c0 = chunk.candidates[0]
            if c0.content is None or not c0.content.parts:
                continue
            for part in c0.content.parts:
                if hasattr(part, "function_call") and part.function_call:
                    func_call = part.function_call
                    func_name = func_call.name
                    func_args = func_call.args
                    args_str = json.dumps(func_args, sort_keys=True, ensure_ascii=False)
                    call_id = f"call_{func_name}_{abs(hash(args_str))}"
                    ts = getattr(part, "thought_signature", None)
                    ts_client = _thought_signature_for_client(ts)

                    if call_id not in tool_calls_accumulator:
                        tool_calls_accumulator[call_id] = {
                            "id": call_id, "type": "function",
                            "function": {"name": func_name, "arguments": args_str},
                            "index": tool_call_index,
                        }
                        tool_call_index += 1
                    if ts_client is not None:
                        tool_calls_accumulator[call_id]["extra_content"] = {
                            "google": {"thought_signature": ts_client},
                        }
                    if ts is not None and isinstance(ts, bytes):
                        store_thought_sig_for_gemini(
                            config.get("_thought_sig_session_key"), call_id, ts,
                        )
                    yield {
                        "index": tool_calls_accumulator[call_id]["index"],
                        "id": call_id, "type": "function",
                        "function": {"name": func_name, "arguments": args_str},
                        **({"extra_content": {"google": {"thought_signature": ts_client}}}
                           if ts_client is not None else {}),
                    }, "tool_calls", self._usage(chunk, config.get("pricing"))

                elif hasattr(part, "thought") and part.thought:
                    yield part.text, "reasoning", self._usage(chunk, config.get("pricing"))
                elif hasattr(part, "text") and part.text:
                    yield part.text, "content", self._usage(chunk, config.get("pricing"))

        if last_chunk:
            keywords, references = self.extract_grounding_info(last_chunk)
            if keywords or references:
                yield self.format_grounding_info(keywords, references), "content", \
                    self._usage(last_chunk, config.get("pricing"))

        self._stream_log(config, model_name, request_body, raw_events=raw_events)

    # ------------------------------------------------------------------
    # 错误分类 + 格式
    # ------------------------------------------------------------------

    def _is_location_unsupported(self, msg: str) -> bool:
        return "FAILED_PRECONDITION" in msg and "location is not supported" in msg.lower()

    def _is_overloaded(self, msg: str) -> bool:
        ml = msg.lower()
        return "503" in msg or "unavailable" in ml or "overloaded" in ml

    def _is_ssl_error(self, msg: str) -> bool:
        ml = msg.lower()
        keywords = ["ssl", "eof", "unexpectedeof", "protocol", "connection",
                     "ssl.c", "unexpected_eof_while_reading",
                     "eof occurred in violation"]
        return any(k in ml for k in keywords)

    def _gemini_error_message(self, msg: str) -> str:
        if "PERMISSION_DENIED" in msg:
            return f"API调用失败：API密钥权限被拒绝，可能已被暂停使用。\n\n详细错误：{msg}"
        if "RESOURCE_EXHAUSTED" in msg:
            return f"API调用失败：配额已用尽。\n\n详细错误：{msg}"
        if "INVALID_ARGUMENT" in msg:
            return f"API调用失败：请求参数无效。\n\n详细错误：{msg}"
        return f"API调用失败：{msg}"

    def _generate_with_retry(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        max_retries = 10
        retry_delay = 1
        _sg_rotated = False
        model_name = config.get("model_name") or ""
        body = {"model": model_name}

        for attempt in range(max_retries + 1):
            try:
                yield from self._generate_once(config, GEMINI_API_KEY)
                return
            except ClientError as e:
                msg = str(e)
                logger.error("[chat_completions] Gemini ClientError: %s", msg, exc_info=True)
                print(f"[ChatCompletions] error_message: {msg}")

                if self._is_location_unsupported(msg):
                    if _sg_rotated:
                        raise
                    try:
                        from app.mihomo import rotate_sg_random
                        new_node = rotate_sg_random()
                        _sg_rotated = True
                        logger.warning(
                            "[chat_completions] Gemini 地区不支持，已 rotate_sg_random() 切换到 %s，重试", new_node,
                        )
                        continue
                    except Exception as rot_err:
                        logger.exception("[chat_completions] rotate_sg_random() 失败: %s", rot_err)
                        self._stream_log(config, model_name, body, status_code=0, error_message=msg)
                        yield from self._emit_error(
                            f"API调用失败：地区不支持，且切换代理节点失败。\n\n详细错误：{msg}")
                        return

                if self._is_ssl_error(msg) and attempt < max_retries:
                    wait = retry_delay * (2 ** attempt)
                    print(f"[ChatCompletions] SSL error on attempt {attempt + 1}/{max_retries}, retrying in {wait}s")
                    time.sleep(wait)
                    continue

                self._stream_log(config, model_name, body, status_code=0, error_message=msg)
                yield from self._emit_error(self._gemini_error_message(msg))
                return

            except Exception as e:
                msg = str(e)
                if self._is_ssl_error(msg) and attempt < max_retries:
                    wait = retry_delay * (2 ** attempt)
                    print(f"[ChatCompletions] SSL error on attempt {attempt + 1}/{max_retries}, retrying in {wait}s")
                    time.sleep(wait)
                    continue
                logger.error("[chat_completions] Gemini 上游异常: %s", e, exc_info=True)
                self._stream_log(config, model_name, body, status_code=0,
                                 raw_events=[], error_message=msg)
                yield from self._emit_error(f"服务器内部错误：{str(e)}")
                return

    # ------------------------------------------------------------------
    # 公开入口
    # ------------------------------------------------------------------

    def generate(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        yield from self._generate_with_retry(config)
