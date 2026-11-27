"""Gemini Internal（Google Cloud Code / v1internal）直连协议：OpenAI Chat → v1internal Gemini。

绕过 CLIProxyAPI（CPA）：网关直接复用 CPA auth 文件里的 OAuth refresh_token 刷新
access_token，把 chat/completions 请求转成 Antigravity 的
`v1internal:streamGenerateContent`，再把 Gemini SSE 还原成内部事件流。

上游只接受 identity/gzip（zstd 返回 415）。真实 agent 请求体 p50 约 1.27MB，
gzip 后约 390KB；上行慢时压缩可省数秒 TTFT（实测 CPA 侧 p50 7.46s → 5.95s）。
"""

import asyncio
import base64
import gzip
import json
import logging
import os
import time
import uuid
from glob import glob
from typing import Any, AsyncIterator, Dict, Optional, Tuple

import httpx

from ..events import Event, EventKind
from ..http_client import get_client
from ..messages import (
    find_function_name_by_tool_call_id,
    get_thought_sig_for_gemini,
    store_thought_sig_for_gemini,
    strip_gemini_forbidden_params,
)
from ..settings import CLASH_PROXY_URL
from .base import stream_log
from .channel import resolve_channel

logger = logging.getLogger(__name__)

DAILY_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com"
STREAM_PATH = "/v1internal:streamGenerateContent?alt=sse"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
CLIENT_ID = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
CLIENT_SECRET = "***REMOVED***"
DEFAULT_USER_AGENT = (
    "antigravity/cli/1.5.18 (aidev_client; os_type=linux; arch=amd64; "
    "cl=1030252320; auth_method=consumer)"
)
DEFAULT_AUTH_DIR = "~/.cli-proxy-api/auths"
GZIP_MIN_BYTES = 1024
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)
_TOKEN_SKEW_SECONDS = 120

# Gemini proto-JSON 不接受的 JSON Schema 关键字由 messages.strip_gemini_forbidden_params
# 统一处理（与 gemini 协议共用同一套规则）。
# thoughtSignature 回放缓存同样复用 messages.store_thought_sig_for_gemini（session_key 维度），
# 多轮工具调用必须把上一轮 functionCall 的签名带回，否则 thinking 模型返回 400。


def _signature_b64(value: Any) -> str:
    """签名统一成 proto-JSON 需要的 base64 字符串（兼容 bytes 与 'base64:' 前缀）。"""
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, str):
        return value[len("base64:"):] if value.startswith("base64:") else value
    return ""


def _label(config: dict) -> str:
    return config.get("_provider_label") or "antigravity"


def _auth_file() -> Optional[str]:
    """选择第一个可用的 Antigravity auth 文件（跳过 disabled）。"""
    explicit = os.environ.get("ANTIGRAVITY_AUTH_FILE", "").strip()
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for path in sorted(glob(os.path.join(DEFAULT_AUTH_DIR, "antigravity-*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                auth = json.load(f)
        except (OSError, ValueError):
            continue
        if not auth.get("disabled"):
            return path
    return None


_token_cache: Dict[str, Tuple[str, float]] = {}
_token_lock = asyncio.Lock()


async def _refresh_token(auth: dict, proxy: Optional[str]) -> Optional[Tuple[str, float]]:
    """用 refresh_token 换 access_token，返回 (token, 过期时间)。"""
    refresh_token = str(auth.get("refresh_token") or "").strip()
    if not refresh_token:
        return None
    client = get_client(proxy)
    try:
        resp = await client.post(
            TOKEN_ENDPOINT,
            data={
                "grant_type": "refresh_token",
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "refresh_token": refresh_token,
            },
            timeout=httpx.Timeout(30.0, connect=10.0),
        )
    except (httpx.HTTPError, OSError) as exc:
        logger.warning("antigravity: token refresh failed: %s", exc)
        return None
    if resp.status_code != 200:
        logger.warning("antigravity: token refresh HTTP %s: %s", resp.status_code, resp.text[:200])
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    token = str(data.get("access_token") or "").strip()
    if not token:
        return None
    expires_in = int(data.get("expires_in") or 3600)
    return token, time.time() + expires_in


async def _access_token(proxy: Optional[str]) -> Tuple[Optional[str], str]:
    """返回 (access_token, user_agent)；token 失效时自动刷新并缓存。"""
    path = _auth_file()
    if not path:
        return None, DEFAULT_USER_AGENT
    try:
        with open(path, encoding="utf-8") as f:
            auth = json.load(f)
    except (OSError, ValueError):
        return None, DEFAULT_USER_AGENT
    user_agent = str((auth.get("headers") or {}).get("User-Agent") or DEFAULT_USER_AGENT)
    token = str(auth.get("access_token") or "").strip()
    cached = _token_cache.get(path)
    if cached and time.time() < cached[1] - _TOKEN_SKEW_SECONDS:
        return cached[0], user_agent
    expires_at = 0.0
    try:
        expires_at = float(auth.get("timestamp") or 0) / 1000.0 + float(auth.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_at = 0.0
    if token and time.time() < expires_at - _TOKEN_SKEW_SECONDS:
        _token_cache[path] = (token, expires_at)
        return token, user_agent
    async with _token_lock:
        cached = _token_cache.get(path)
        if cached and time.time() < cached[1] - _TOKEN_SKEW_SECONDS:
            return cached[0], user_agent
        refreshed = await _refresh_token(auth, proxy)
        if refreshed:
            _token_cache[path] = refreshed
            return refreshed[0], user_agent
    return (token or None), user_agent


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def _image_part(item: dict) -> Optional[dict]:
    """把 OpenAI image_url 转成 Gemini inlineData；仅支持 data URL。"""
    image = item.get("image_url")
    url = image.get("url") if isinstance(image, dict) else image
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    header, _, payload = url.partition(",")
    mime = header[len("data:"):].split(";")[0] or "image/png"
    try:
        data = base64.b64decode(payload)
    except (ValueError, TypeError):
        return None
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")}}


def _convert_messages(messages: list, session_key: str = "") -> Tuple[list, str]:
    """OpenAI chat messages → (Gemini contents, system instruction)。

    签名回放与 tool_call → function 名映射复用 messages.py 的实现，与 gemini 协议
    （SDK 路径）保持同一套 session 语义。
    """
    contents: list = []
    system_parts: list = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role == "system":
            text = _text_of(content)
            if text:
                system_parts.append(text)
        elif role == "user":
            parts = []
            text = _text_of(content)
            if text:
                parts.append({"text": text})
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image_url":
                        part = _image_part(item)
                        if part:
                            parts.append(part)
            if parts:
                contents.append({"role": "user", "parts": parts})
        elif role == "assistant":
            parts = []
            text = _text_of(content)
            if text:
                parts.append({"text": text})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                call_id = str(call.get("id") or "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, ValueError):
                    args = {}
                part = {"functionCall": {"name": name, "args": args}}
                if call_id:
                    part["functionCall"]["id"] = call_id
                signature = _signature_b64(
                    call.get("thought_signature")
                    or (call.get("extra_content") or {}).get("google", {}).get("thought_signature")
                )
                if not signature and call_id:
                    cached = get_thought_sig_for_gemini(session_key, call_id)
                    if cached is not None:
                        signature = _signature_b64(cached)
                if signature:
                    part["thoughtSignature"] = signature
                parts.append(part)
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            name = str(msg.get("name") or find_function_name_by_tool_call_id(messages, call_id) or "tool")
            raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            try:
                result = json.loads(raw)
            except (TypeError, ValueError):
                result = {"result": raw}
            if not isinstance(result, dict):
                result = {"result": result}
            contents.append({"role": "user", "parts": [{"functionResponse": {"name": name, "response": result}}]})
    return contents, "\n".join(system_parts)


def _convert_tools(tools: list) -> list:
    declarations = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        decl = {"name": fn["name"]}
        if fn.get("description"):
            decl["description"] = fn["description"]
        if fn.get("parameters"):
            decl["parameters"] = strip_gemini_forbidden_params(fn["parameters"])
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _usage_of(chunk: dict, current: dict) -> dict:
    response = chunk.get("response") or {}
    meta = response.get("usageMetadata") or {}
    if not meta:
        return current
    return {
        "prompt_tokens": int(meta.get("promptTokenCount") or current.get("prompt_tokens") or 0),
        "completion_tokens": int(meta.get("candidatesTokenCount") or current.get("completion_tokens") or 0),
        "total_tokens": int(meta.get("totalTokenCount") or current.get("total_tokens") or 0),
    }


def _encode_body(payload: dict) -> Tuple[bytes, bool]:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) < GZIP_MIN_BYTES:
        return raw, False
    return gzip.compress(raw, compresslevel=1), True


class GeminiInternalProtocol:
    """Antigravity 直连协议（chat/completions 契约 → v1internal Gemini）。"""

    def __init__(self, ctx):
        self.messages = ctx.messages
        self.tools = ctx.tools
        self.tool_choice = ctx.tool_choice
        self.session = ctx.session

    async def generate(self, config: dict) -> AsyncIterator[Event]:
        config = resolve_channel(config)
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config")
        base_url = (config.get("base_url") or DAILY_ENDPOINT).rstrip("/")
        upstream_url = f"{base_url}{config.get('path') or STREAM_PATH}"

        proxy = config.get("proxy")
        if proxy is None:
            proxy = CLASH_PROXY_URL
        token, user_agent = await _access_token(proxy)
        if not token:
            err = "antigravity: no usable credential; check ANTIGRAVITY_AUTH_FILE or CPA auth dir"
            stream_log(_label(config), config, model_name, upstream_url, {}, status_code=401,
                       error_message=err)
            yield Event(EventKind.UPSTREAM_ERROR, err, None, {"phase": "before_emit"})
            return

        session_key = str(config.get("_thought_sig_session_key") or self.session or "")
        contents, system_text = _convert_messages(self.messages, session_key)
        request: dict = {"contents": contents, "sessionId": self.session or str(int(time.time() * 1000))}
        if system_text:
            request["systemInstruction"] = {"parts": [{"text": system_text}]}
        tools = _convert_tools(self.tools)
        if tools:
            request["tools"] = tools
            request["toolConfig"] = {"functionCallingConfig": {"mode": "VALIDATED"}}
        generation = {}
        if config.get("max_tokens"):
            generation["maxOutputTokens"] = int(config["max_tokens"])
        if config.get("temperature") is not None:
            generation["temperature"] = config["temperature"]
        if config.get("top_p") is not None:
            generation["topP"] = config["top_p"]
        if generation:
            request["generationConfig"] = generation

        now_ms = int(time.time() * 1000)
        payload = {
            "model": model_name,
            "project": str(config.get("project_id") or "aicode-consumers"),
            "requestType": "agent",
            "userAgent": "antigravity",
            "requestId": f"agent/{uuid.uuid4()}/{now_ms}/{uuid.uuid4()}/1",
            "request": request,
        }
        body, compressed = _encode_body(payload)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": user_agent,
        }
        if compressed:
            headers["Content-Encoding"] = "gzip"

        raw_events: list = []
        usage: dict = {}
        tool_index = 0
        generation_id = ""
        try:
            client = get_client(proxy)
            async with client.stream("POST", upstream_url, headers=headers, content=body,
                                     timeout=_UPSTREAM_TIMEOUT) as resp:
                if resp.status_code != 200:
                    error_body = (await resp.aread())[:2000].decode("utf-8", "replace")
                    err = f"{_label(config)} API error ({resp.status_code}): {error_body[:500]}"
                    logger.error("%s", err)
                    stream_log(_label(config), config, model_name, upstream_url, payload,
                               status_code=resp.status_code, raw_events=[{"raw": error_body}],
                               error_message=err)
                    yield Event(EventKind.UPSTREAM_ERROR, err, None, {"phase": "before_emit"})
                    return
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: "):].strip()
                    if not data:
                        continue
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    raw_events.append(chunk)
                    if not generation_id:
                        generation_id = str(chunk.get("traceId") or (chunk.get("response") or {}).get("responseId") or "")
                    usage = _usage_of(chunk, usage)
                    response = chunk.get("response") or {}
                    for candidate in response.get("candidates") or []:
                        content = candidate.get("content") or {}
                        pending_signature = ""
                        for part in content.get("parts") or []:
                            signature = str(part.get("thoughtSignature") or "")
                            if part.get("functionCall"):
                                call = part["functionCall"]
                                name = str(call.get("name") or "")
                                args = call.get("args") or {}
                                call_id = str(call.get("id") or f"call_{uuid.uuid4().hex[:16]}")
                                effective = signature or pending_signature
                                if effective:
                                    try:
                                        sig_bytes = base64.b64decode(effective)
                                    except (ValueError, TypeError):
                                        sig_bytes = effective.encode("utf-8", "ignore")
                                    # session_key 为空时 key 退化为 ":call_id"，同进程内仍可回放。
                                    store_thought_sig_for_gemini(session_key, call_id, sig_bytes)
                                yield Event(EventKind.TOOL_CALL_START,
                                            {"index": tool_index, "id": call_id, "name": name}, usage)
                                yield Event(EventKind.TOOL_CALL_END,
                                            {"index": tool_index, "id": call_id,
                                             "function": {"name": name,
                                                          "arguments": json.dumps(args, ensure_ascii=False)}},
                                            usage)
                                tool_index += 1
                            elif part.get("text"):
                                text = str(part["text"])
                                if part.get("thought"):
                                    yield Event(EventKind.REASONING_DELTA, text, usage)
                                else:
                                    yield Event(EventKind.TEXT_DELTA, text, usage)
                            if signature and not part.get("functionCall"):
                                pending_signature = signature
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise
        except asyncio.CancelledError:
            raise
        except (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError, OSError) as exc:
            logger.warning("antigravity: 流式响应异常: %s", exc)
            yield Event(EventKind.TEXT_DELTA, "流式响应被远程中断，请重试。", usage)
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       raw_events=raw_events, error_message=str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("antigravity: 上游请求失败: %s", exc)
            yield Event(EventKind.TEXT_DELTA, "上游请求失败，请重试。", usage)
            stream_log(_label(config), config, model_name, upstream_url, payload,
                       raw_events=raw_events, error_message=str(exc))
            return

        if generation_id:
            yield Event(EventKind.GENERATION_ID, generation_id, usage)
        yield Event(EventKind.TEXT_DELTA, "", usage)
        stream_log(_label(config), config, model_name, upstream_url, payload,
                   raw_events=raw_events)


# 兼容别名：与其余协议类的命名保持一致。
GeminiInternalProvider = GeminiInternalProtocol