"""Gemini 协议：标准 Gemini API 与 Antigravity v1internal 两种 HTTP 传输。

两者共用消息/tools/thinking/usage 构造与 SSE 解析，只在 endpoint、鉴权、
请求 envelope、响应解包上不同；不依赖 google-genai SDK。

- 标准传输：`POST {base}/v1beta/models/{model}:streamGenerateContent?alt=sse`
  鉴权用 `x-goog-api-key`，响应直接是 `{candidates, usageMetadata}`。
- v1internal 传输：Cloud Code 私有端点，OAuth Bearer + envelope，响应多一层
  `{"response":{...}}`，只接受 identity/gzip（zstd 415）。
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
from typing import AsyncIterator, Callable, Optional, Tuple

import httpx

from ..events import Event, chunk_to_event
from ..http_client import get_client
from ..logging.stream_log import write_async as write_raw_stream_log
from ..messages import (
    build_gemini_contents_dict,
    convert_openai_tools_to_gemini_dict,
    store_thought_sig_for_gemini,
)
from ..settings import CLASH_PROXY_URL, GEMINI_API_KEY
from .base import (
    CHUNK_CONTENT,
    CHUNK_IMAGES,
    CHUNK_REASONING,
    CHUNK_TOOL_CALLS,
    emit_error,
)
from .channel import resolve_channel

logger = logging.getLogger(__name__)

GEMINI_DEFAULT_BASE = "https://generativelanguage.googleapis.com"
GEMINI_STREAM_PATH = "/v1beta/models/{model}:streamGenerateContent?alt=sse"
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)

# ── Antigravity（Cloud Code v1internal）常量 ────────────────────────────────
DAILY_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com"
INTERNAL_STREAM_PATH = "/v1internal:streamGenerateContent?alt=sse"
ANTIGRAVITY_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
# 第三方 CLI 的 OAuth 客户端标识：client_id 非机密；client_secret 必须由环境变量提供，
# 仓库不保存任何版本（公开副本用 ANTIGRAVITY_CLIENT_SECRET 注入）。
ANTIGRAVITY_CLIENT_ID = os.environ.get(
    "ANTIGRAVITY_CLIENT_ID",
    "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com",
)
ANTIGRAVITY_CLIENT_SECRET = os.environ.get("ANTIGRAVITY_CLIENT_SECRET", "").strip()
ANTIGRAVITY_DEFAULT_USER_AGENT = (
    "antigravity/cli/1.5.18 (aidev_client; os_type=linux; arch=amd64; "
    "cl=1030252320; auth_method=consumer)"
)
ANTIGRAVITY_AUTH_DIR = os.environ.get(
    "ANTIGRAVITY_AUTH_DIR", os.path.expanduser("~/.cli-proxy-api/auths")
)
ANTIGRAVITY_GZIP_MIN_BYTES = 1024
_ANTIGRAVITY_TOKEN_SKEW = 120
_antigravity_token_cache: dict = {}
_antigravity_token_lock = asyncio.Lock()


class GeminiUpstreamError(RuntimeError):
    """上游 HTTP 非 200；由 _generate_with_retry 统一分类（地区/配额/参数）。"""

    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"Gemini {status}: {body}")


def _antigravity_auth_file() -> Optional[str]:
    """选择第一个可用的 Antigravity auth 文件（跳过 disabled）。"""
    explicit = os.environ.get("ANTIGRAVITY_AUTH_FILE", "").strip()
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for path in sorted(glob(os.path.join(ANTIGRAVITY_AUTH_DIR, "antigravity-*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                auth = json.load(f)
        except (OSError, ValueError):
            continue
        if not auth.get("disabled"):
            return path
    return None


async def _refresh_antigravity_token(auth: dict, proxy: Optional[str]):
    refresh_token = str(auth.get("refresh_token") or "").strip()
    if not refresh_token:
        return None
    if not ANTIGRAVITY_CLIENT_SECRET:
        logger.warning("antigravity: ANTIGRAVITY_CLIENT_SECRET 未配置，跳过 token 刷新")
        return None
    try:
        resp = await get_client(proxy).post(
            ANTIGRAVITY_TOKEN_ENDPOINT,
            data={
                "grant_type": "refresh_token",
                "client_id": ANTIGRAVITY_CLIENT_ID,
                "client_secret": ANTIGRAVITY_CLIENT_SECRET,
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
    return token, time.time() + int(data.get("expires_in") or 3600)


async def _antigravity_access_token(proxy: Optional[str]) -> Tuple[Optional[str], str]:
    """返回 (access_token, user_agent)；过期时用 refresh_token 换新并缓存。"""
    path = _antigravity_auth_file()
    if not path:
        return None, ANTIGRAVITY_DEFAULT_USER_AGENT
    try:
        with open(path, encoding="utf-8") as f:
            auth = json.load(f)
    except (OSError, ValueError):
        return None, ANTIGRAVITY_DEFAULT_USER_AGENT
    user_agent = str((auth.get("headers") or {}).get("User-Agent") or ANTIGRAVITY_DEFAULT_USER_AGENT)
    token = str(auth.get("access_token") or "").strip()
    cached = _antigravity_token_cache.get(path)
    if cached and time.time() < cached[1] - _ANTIGRAVITY_TOKEN_SKEW:
        return cached[0], user_agent
    try:
        expires_at = float(auth.get("timestamp") or 0) / 1000.0 + float(auth.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_at = 0.0
    if token and time.time() < expires_at - _ANTIGRAVITY_TOKEN_SKEW:
        _antigravity_token_cache[path] = (token, expires_at)
        return token, user_agent
    async with _antigravity_token_lock:
        cached = _antigravity_token_cache.get(path)
        if cached and time.time() < cached[1] - _ANTIGRAVITY_TOKEN_SKEW:
            return cached[0], user_agent
        refreshed = await _refresh_antigravity_token(auth, proxy)
        if refreshed:
            _antigravity_token_cache[path] = refreshed
            return refreshed[0], user_agent
    return (token or None), user_agent


class GeminiProtocol:
    """Gemini 协议基类：请求构造 + SSE 事件解析；传输差异由子类覆盖。"""

    def __init__(self, ctx):
        self.messages = ctx.messages
        self.tools = ctx.tools
        self.prompt = ctx.prompt
        self.session = ctx.session

    # ── 请求构造（两种传输共用）────────────────────────────────────────────
    def _build_contents(self, config: dict) -> list[dict]:
        return build_gemini_contents_dict(
            self.messages,
            session_key=config.get("_thought_sig_session_key") or self.session or "default",
        )

    def _build_payload(self, config: dict) -> dict:
        payload: dict = {"contents": self._build_contents(config)}
        tools = convert_openai_tools_to_gemini_dict(self.tools)
        if config.get("use_web_search") or self._need_web_search(self.prompt):
            tools.append({"googleSearch": {}})
        if tools:
            payload["tools"] = tools
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "VALIDATED"}}
        reasoning = config.get("reasoning") or {}
        payload["generationConfig"] = {
            "thinkingConfig": {"includeThoughts": bool(reasoning and reasoning.get("enabled"))},
        }
        return payload

    # ── 传输差异（子类覆盖）────────────────────────────────────────────────
    def _endpoint(self, config: dict, model_name: str, api_key: str) -> Tuple[str, dict]:
        base = (config.get("base_url") or GEMINI_DEFAULT_BASE).rstrip("/")
        return f"{base}{GEMINI_STREAM_PATH.format(model=model_name)}", {"x-goog-api-key": api_key}

    async def _auth_headers(self, config: dict) -> dict:
        return {}

    def _wrap_payload(self, payload: dict, config: dict, model_name: str) -> dict:
        return payload

    def _unwrap_chunk(self) -> bool:
        return False

    def _encode_body(self, payload: dict) -> Tuple[bytes, dict]:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), {}

    # ── 公共 HTTP/SSE 传输 ─────────────────────────────────────────────────
    async def _generate_once(self, config: dict, api_key: str) -> AsyncIterator[Tuple[dict, str, dict]]:
        model_name = config.get("model_name", "")
        url, headers = self._endpoint(config, model_name, api_key)
        headers.update(await self._auth_headers(config))
        payload = self._wrap_payload(self._build_payload(config), config, model_name)
        body, extra_headers = self._encode_body(payload)
        headers.update(extra_headers)
        proxy = config.get("proxy")
        if proxy is None:
            proxy = CLASH_PROXY_URL
        session_key = config.get("_thought_sig_session_key") or self.session or "default"
        try:
            async with get_client(proxy).stream(
                "POST", url, headers=headers, content=body, timeout=_UPSTREAM_TIMEOUT,
            ) as resp:
                if resp.status_code != 200:
                    err_body = (await resp.aread())[:4000].decode("utf-8", "replace")
                    self._stream_log(config, model_name, payload, status_code=resp.status_code,
                                     raw_events=[{"raw": err_body}], error_message=err_body[:500])
                    raise GeminiUpstreamError(resp.status_code, err_body)
                async for chunk in self._iter_sse(resp):
                    for item in self._events_from_chunk(chunk, config, session_key):
                        yield item
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise
        except asyncio.CancelledError:
            raise

    async def _iter_sse(self, resp) -> AsyncIterator[dict]:
        unwrap = self._unwrap_chunk()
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
            if unwrap:
                chunk = chunk.get("response") or {}
            yield chunk

    def _events_from_chunk(self, chunk: dict, config: dict, session_key: str):
        usage = self._usage_dict(chunk.get("usageMetadata"), config.get("pricing"))
        for candidate in chunk.get("candidates") or []:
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
                        store_thought_sig_for_gemini(session_key, call_id, sig_bytes)
                    tc = [{
                        "id": call_id, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                        "thought_signature": f"base64:{effective}" if effective else None,
                    }]
                    yield (tc, CHUNK_TOOL_CALLS, usage)
                elif part.get("text"):
                    if part.get("thought"):
                        yield (part["text"], CHUNK_REASONING, usage)
                    else:
                        yield (part["text"], CHUNK_CONTENT, usage)
                elif part.get("inlineData"):
                    inline = part["inlineData"]
                    mime = inline.get("mimeType") or "image/png"
                    yield (
                        [{"image_url": {"url": f"data:{mime};base64,{inline.get('data') or ''}"}}],
                        CHUNK_IMAGES,
                        usage,
                    )
                if signature and not part.get("functionCall"):
                    pending_signature = signature

    # ── usage / 辅助 ───────────────────────────────────────────────────────
    def _usage_dict(self, meta: Optional[dict], pricing: Callable = None) -> dict:
        if not meta:
            return {}
        return self._usage_values(
            int(meta.get("promptTokenCount") or 0),
            int(meta.get("candidatesTokenCount") or 0),
            int(meta.get("cachedContentTokenCount") or 0),
            pricing,
        )

    def _usage_values(self, in_toks: int, out_toks: int, cr: int, pricing: Callable = None) -> dict:
        usage = {"prompt_tokens": in_toks, "completion_tokens": out_toks, "cache_read_tokens": cr}
        if pricing:
            usage["cost_breakdown"] = pricing(in_toks, out_toks, cr)
        return usage

    def _need_web_search(self, prompt: str) -> bool:
        p = prompt.strip()
        return p.endswith("??") or p.endswith("？？")

    def _stream_log(self, config, model_name, body, **kwargs):
        try:
            write_raw_stream_log(model=model_name, request_body=body, **kwargs)
        except Exception:
            pass

    async def generate(self, config: dict) -> AsyncIterator[Event]:
        config = resolve_channel(config)
        async for value, typ, usage in self._generate_with_retry(config):
            yield chunk_to_event(value, typ, usage)

    # ── 错误分类与重试 ─────────────────────────────────────────────────────
    def _is_ssl_error(self, msg: str) -> bool:
        ml = msg.lower()
        return any(k in ml for k in ["ssl", "eof", "unexpectedeof", "protocol", "connection", "ssl.c"])

    def _gemini_error_message(self, msg: str) -> str:
        if "PERMISSION_DENIED" in msg:
            return f"API调用失败：API密钥权限被拒绝。\n\n{msg}"
        if "RESOURCE_EXHAUSTED" in msg:
            return f"API调用失败：配额已用尽。\n\n{msg}"
        if "INVALID_ARGUMENT" in msg:
            return f"API调用失败：请求参数无效。\n\n{msg}"
        return f"API调用失败：{msg}"

    async def _generate_with_retry(self, config: dict) -> AsyncIterator[Tuple[dict, str, dict]]:
        max_retries = 10
        retry_delay = 1
        _sg_rotated = False
        model_name = config.get("model_name", "")
        for attempt in range(max_retries + 1):
            try:
                async for item in self._generate_once(config, config.get("api_key") or GEMINI_API_KEY):
                    yield item
                return
            except GeminiUpstreamError as e:
                msg = str(e)
                logger.error("[chat_completions] Gemini upstream error: %s", msg)
                if "FAILED_PRECONDITION" in msg and "location is not supported" in msg.lower():
                    if _sg_rotated:
                        for item in emit_error(self._gemini_error_message(msg)):
                            yield item
                        return
                    try:
                        from ..mihomo import rotate_sg_random
                        new_node = await asyncio.to_thread(rotate_sg_random)
                        _sg_rotated = True
                        logger.warning("Gemini 地区不支持，已 rotate_sg_random() 切换到 %s，重试", new_node)
                        continue
                    except Exception as rot_err:
                        logger.exception("rotate_sg_random() 失败: %s", rot_err)
                        for item in emit_error(f"API失败：地区不支持，且切换代理节点失败。\n\n{msg}"):
                            yield item
                        return
                if self._is_ssl_error(msg) and attempt < max_retries:
                    await asyncio.sleep(retry_delay * (2 ** attempt))
                    continue
                for item in emit_error(self._gemini_error_message(msg)):
                    yield item
                return
            except Exception as e:
                msg = str(e)
                if isinstance(e, asyncio.CancelledError):
                    raise
                if self._is_ssl_error(msg) and attempt < max_retries:
                    await asyncio.sleep(retry_delay * (2 ** attempt))
                    continue
                logger.error("[chat_completions] Gemini 上游异常: %s", e, exc_info=True)
                self._stream_log(config, model_name, {}, status_code=0, raw_events=[], error_message=msg)
                for item in emit_error(f"服务器内部错误：{str(e)}"):
                    yield item
                return


class GeminiInternalProtocol(GeminiProtocol):
    """Antigravity 直连传输：协议语义继承基类，只覆盖 endpoint/鉴权/envelope/解包/压缩。"""

    def _endpoint(self, config: dict, model_name: str, api_key: str) -> Tuple[str, dict]:
        base = (config.get("base_url") or DAILY_ENDPOINT).rstrip("/")
        return f"{base}{config.get('path') or INTERNAL_STREAM_PATH}", {}

    async def _auth_headers(self, config: dict) -> dict:
        proxy = config.get("proxy")
        if proxy is None:
            proxy = CLASH_PROXY_URL
        token, user_agent = await _antigravity_access_token(proxy)
        if not token:
            raise GeminiUpstreamError(
                401,
                "Antigravity 凭证不可用（检查 ANTIGRAVITY_AUTH_FILE 或 CPA auth 目录）",
            )
        return {"Authorization": f"Bearer {token}", "User-Agent": user_agent}

    def _wrap_payload(self, payload: dict, config: dict, model_name: str) -> dict:
        request = {**payload, "sessionId": self.session or str(int(time.time() * 1000))}
        # SDK 语义的 functionResponse 角色是 function；Antigravity 只认 user/model。
        for content in request.get("contents") or []:
            if content.get("role") == "function":
                content["role"] = "user"
        now_ms = int(time.time() * 1000)
        return {
            "model": model_name,
            "project": str(config.get("project_id") or "aicode-consumers"),
            "requestType": "agent",
            "userAgent": "antigravity",
            "requestId": f"agent/{uuid.uuid4()}/{now_ms}/{uuid.uuid4()}/1",
            "request": request,
        }

    def _unwrap_chunk(self) -> bool:
        return True

    def _encode_body(self, payload: dict) -> Tuple[bytes, dict]:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) < ANTIGRAVITY_GZIP_MIN_BYTES:
            return raw, {}
        return gzip.compress(raw, compresslevel=1), {"Content-Encoding": "gzip"}


# 兼容别名（PROP-070）
GeminiProvider = GeminiProtocol
GeminiInternalProvider = GeminiInternalProtocol