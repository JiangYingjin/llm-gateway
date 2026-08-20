"""OpenAI Responses API Provider — 通用 Responses 端点上游（默认 rawchat.cn）.

与 OpenAIChatCompletionsProvider 的区别：上游走 `POST {base_url}/responses`（Responses 协议），
而不是 `/chat/completions`。适用于 rawchat 等只开放 Responses API 的中转站。

使用 httpx（同步流式）与现有 provider 的同步生成器架构兼容；支持客户端取消
（_stream_cancel_context，与 OpenAIChatCompletionsProvider 相同的 queue + thread 模式）。

图像输入：http(s) 图片 URL 会在本地预下载转为 data URL（rawchat 等服务端下载外部
图片常被目标站拒绝），data URL 原样透传。
"""

import base64
import json
import logging
import queue
import threading
import time
from typing import Any, Dict, Iterator, Tuple

import httpx

from ..messages import build_responses_input
from ..secrets import RAWCHAT_BASE_URL, RAWCHAT_API_KEY
from ..settings import USD_TO_CNY_EXCHANGE_RATE
from ..redis import rd
from .base import (
    CHUNK_CONTENT,
    CHUNK_REASONING,
    CHUNK_IMAGES,
    CHUNK_TOOL_CALLS,
    CHUNK_TOOL_CALL_DELTA,
    CHUNK_GENERATION_ID,
    CHUNK_UPSTREAM_ERROR,
    stream_log,
)
from .channel import resolve_channel

logger = logging.getLogger(__name__)

_UPSTREAM_CONNECT_RETRIES = 2
_UPSTREAM_RETRY_BACKOFF = 0.5

_TTFT_TIMEOUT = 8.0
_TTFT_RETRIES = 8

_REASONING_TYPES = ("response.reasoning_summary_text.delta", "response.reasoning.delta", "response.reasoning_text.delta")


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
    is_error = (
        typ == "error"
        or typ.endswith((".error", ".failed", ".cancelled", ".incomplete"))
        or status in {"failed", "cancelled", "incomplete", "error"}
    )
    if not is_error:
        return None

    error = response.get("error") or chunk.get("error") or {}
    message = error.get("message") if isinstance(error, dict) else str(error)
    return message or f"Responses SSE error event: {typ or status or 'unknown'}"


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


def _tools_to_responses(tools: list) -> list:
    """OpenAI Chat Completions tools → Responses API tools（function 定义平铺）。"""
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
        else:
            out.append(dict(t))
    return out


def _openai_tool_calls(tool_calls: list) -> list:
    """Responses function_call items → OpenAI Chat Completions tool_calls 格式。"""
    return [{"id": tc["id"], "type": "function",
             "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"}}
            for tc in tool_calls if tc.get("id") and tc.get("name")]


def _materialize_images(messages: list) -> list:
    """把 http(s) 图片 URL 预下载转为 data URL（rawchat 服务端下载外部图片不稳定）。

    data URL / 其它内容原样保留；下载失败保留原 URL（rawchat 会再尝试一次）。
    """
    out = []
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
                            resp = httpx.get(url, timeout=15.0, follow_redirects=True, trust_env=False)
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


class OpenAIResponsesProtocol:
    """OpenAI Responses 协议（PROP-070）：构造 responses payload + httpx SSE 解析 + CHUNK。
    通道由 channel 层解析并入 config；协议不内置默认通道（保留 RAWCHAT 默认作安全网）。
    """

    def __init__(self, messages: list, tools: list, tool_choice: str):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice

    def generate(self, config: dict) -> Iterator[Tuple[str, str, dict]]:
        config = resolve_channel(config)
        base_url = (config.get("base_url") or RAWCHAT_BASE_URL).rstrip("/")
        api_key = config.get("api_key") or RAWCHAT_API_KEY
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config")

        reasoning = config.get("reasoning")
        thinking = bool(isinstance(reasoning, dict) and reasoning.get("effort")
                        and str(reasoning.get("effort")).lower() != "none")
        payload: Dict[str, Any] = {
            "model": model_name,
            "input": build_responses_input(_materialize_images(self.messages), thinking=thinking),
            "stream": True,
            "max_output_tokens": config.get("max_tokens") or 8192,
        }
        if reasoning and reasoning.get("effort"):
            # 显式发送（含 effort=none）：deepseek 等服务端默认思考，不发字段≠关闭思考
            payload["reasoning"] = {"effort": reasoning["effort"]}
        temp = config.get("temperature")
        if temp:
            payload["temperature"] = temp
        for k in ("stop", "extra_body", "modalities"):
            v = config.get(k)
            if v:
                payload[k] = v
        if self.tools:
            payload["tools"] = _tools_to_responses(self.tools)
            if self.tool_choice and self.tool_choice != "auto":
                payload["tool_choice"] = self.tool_choice

        upstream_url = f"{base_url}/responses"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        raw_events: list = []
        last_raw_usage: dict | None = None
        _generation_id = ""

        def _write_log(err_msg: str = "") -> None:
            stream_log("openai-responses", config, model_name, upstream_url, payload,
                       status_code=500 if err_msg else 200,
                       raw_events=raw_events, error_message=err_msg)

        def _stream_chunks(_resp):
            """同步解析 httpx SSE，产出 (value, type, usage) 三元组（不带终止哨兵）。"""
            nonlocal last_raw_usage, _generation_id
            tool_calls: list = []
            current_call: dict | None = None
            images: list = []
            completed = False
            last_event_type = ""

            for line in _resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                raw_events.append(chunk)
                if not _generation_id:
                    _generation_id = chunk.get("response", {}).get("id", "") or chunk.get("id", "")
                typ = chunk.get("type", "")
                last_event_type = typ
                error_message = _sse_error_message(chunk)
                if error_message:
                    raise UpstreamResponsesError(error_message)
                if typ == "response.completed":
                    completed = True
                    last_raw_usage = (chunk.get("response") or {}).get("usage")
                elif typ == "response.output_item.added":
                    item = chunk.get("item") or {}
                    if item.get("type") == "function_call":
                        current_call = {"id": item.get("id", ""), "name": item.get("name", ""), "arguments": ""}
                        tool_calls.append(current_call)
                        yield {"index": len(tool_calls) - 1, "id": current_call["id"], "type": "function",
                               "function": {"name": current_call["name"], "arguments": ""}}, CHUNK_TOOL_CALL_DELTA, usage_from_responses(last_raw_usage)
                elif typ == "response.function_call_arguments.delta":
                    if current_call is not None:
                        current_call["arguments"] += chunk.get("delta", "")
                        yield {"index": len(tool_calls) - 1, "id": current_call["id"], "type": "function",
                               "function": {"arguments": chunk.get("delta", "")}}, CHUNK_TOOL_CALL_DELTA, usage_from_responses(last_raw_usage)
                elif typ == "response.output_text.delta":
                    delta = chunk.get("delta", "")
                    if delta:
                        yield delta, CHUNK_CONTENT, usage_from_responses(last_raw_usage)
                elif typ in _REASONING_TYPES:
                    delta = chunk.get("delta", "")
                    if delta:
                        yield delta, CHUNK_REASONING, usage_from_responses(last_raw_usage)
                elif typ in ("response.output_image.delta", "response.output_image.done"):
                    item = chunk.get("item") or chunk.get("part") or {}
                    img_url = (item.get("image_url") or {}).get("url", "") if isinstance(item.get("image_url"), dict) else item.get("image_url", "")
                    b64 = item.get("image_bytes") or item.get("b64_json")
                    if img_url or b64:
                        images.append({"url": img_url, "b64_json": b64} if b64 else {"url": img_url})

            if not completed:
                suffix = f" (last event: {last_event_type})" if last_event_type else ""
                raise UpstreamResponsesError(f"Responses stream ended without response.completed{suffix}")

            usage = _attach_pricing(usage_from_responses(last_raw_usage), config)
            if images:
                yield images, CHUNK_IMAGES, usage
            if tool_calls:
                yield _openai_tool_calls(tool_calls), CHUNK_TOOL_CALLS, usage
            if _generation_id:
                yield _generation_id, CHUNK_GENERATION_ID, usage
            yield "", CHUNK_CONTENT, usage
            _write_log()

        ttft_timeout = float(config.get("ttft_timeout") or _TTFT_TIMEOUT)
        ttft_retries = int(config.get("ttft_retries") or _TTFT_RETRIES)

        def _run_once() -> Iterator[Tuple[str, str, dict]]:
            """单次上游请求：建连 → 读流。首有效事件前超时抛 TTFTTimeoutError。"""
            with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0), trust_env=False) as client:
                for attempt in range(_UPSTREAM_CONNECT_RETRIES + 1):
                    try:
                        request = client.build_request("POST", upstream_url, headers=headers, json=payload)
                        resp = client.send(request, stream=True)
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError) as e:
                        if attempt >= _UPSTREAM_CONNECT_RETRIES:
                            raise
                        logger.warning("OpenAIResponses 上游连接失败，第 %s/%s 次重试: %s", attempt + 1,
                                       _UPSTREAM_CONNECT_RETRIES, e)
                        time.sleep(_UPSTREAM_RETRY_BACKOFF * (2 ** attempt))
                try:
                    if resp.status_code != 200:
                        body = resp.read().decode(errors="replace")
                        err = f"OpenAIResponses API error ({resp.status_code}): {body[:500]}"
                        logger.error(err)
                        stream_log("openai-responses", config, model_name, upstream_url, payload,
                                   status_code=resp.status_code, raw_events=[{"raw": body[:2000]}],
                                   error_message=err)
                        yield err, CHUNK_UPSTREAM_ERROR, {}
                        return

                    sentinel = object()
                    _queue: queue.Queue = queue.Queue(maxsize=128)
                    got_first = {"ok": False}

                    def _producer() -> None:
                        try:
                            for item in _stream_chunks(resp):
                                _queue.put(item)
                                got_first["ok"] = True
                        except Exception as e:  # noqa: BLE001
                            logger.warning("OpenAIResponses 流式解析异常: %s", e)
                            _queue.put((f"上游 Responses 请求失败：{e}", CHUNK_UPSTREAM_ERROR,
                                        _attach_pricing(usage_from_responses(last_raw_usage), config)))
                            _write_log(str(e))
                        finally:
                            try:
                                _queue.put(sentinel)
                            except Exception:
                                pass

                    th = threading.Thread(target=_producer, daemon=True)
                    th.start()
                    while True:
                        try:
                            item = _queue.get(timeout=ttft_timeout if not got_first["ok"] else None)
                        except queue.Empty:
                            raise TTFTTimeoutError(
                                f"上游 {ttft_timeout:g}s 内未收到首个输出事件")
                        if item is sentinel:
                            return
                        got_first["ok"] = True
                        yield item
                finally:
                    resp.close()

        ttft_attempt = 0
        try:
            while True:
                try:
                    for item in _run_once():
                        yield item
                    break
                except TTFTTimeoutError as e:
                    ttft_attempt += 1
                    if ttft_attempt > ttft_retries:
                        logger.warning("OpenAIResponses TTFT 超时重试 %s 次后仍无首字符: %s", ttft_retries, e)
                        yield f"上游 Responses 请求失败：{e}", CHUNK_UPSTREAM_ERROR, {}
                        _write_log(str(e))
                        return
                    logger.warning("OpenAIResponses TTFT 超时，取消旧请求重新发起（%s/%s）: %s",
                                   ttft_attempt, ttft_retries, e)
                    _write_log(f"TTFT 超时重试 {ttft_attempt}/{ttft_retries}: {e}")
        except (httpx.HTTPError, OSError, UpstreamResponsesError) as e:
            logger.warning("OpenAIResponses 流式响应中断: %s", e)
            usage = _attach_pricing(usage_from_responses(last_raw_usage), config)
            yield f"上游 Responses 请求失败：{e}", CHUNK_UPSTREAM_ERROR, usage
            _write_log(str(e))


# 兼容别名（PROP-070）
OpenAIResponsesProvider = OpenAIResponsesProtocol
