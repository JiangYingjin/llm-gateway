import asyncio, base64, gzip, io, json, logging, os, time, uuid
from glob import glob
from typing import AsyncIterator, Callable, Optional, Tuple

import httpx
from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import ClientError

from ..settings import GEMINI_API_KEY, USD_TO_CNY_EXCHANGE_RATE, VERTEXAI_CONFIG, DEBUG, CLASH_PROXY_URL
from ..messages import build_gemini_contents, convert_openai_tools_to_gemini, store_thought_sig_for_gemini
from ..logging.stream_log import write_async as write_raw_stream_log
from ..http_client import get_client
from ..events import chunk_to_event
from .base import (
    CHUNK_CONTENT,
    CHUNK_REASONING,
    CHUNK_IMAGES,
    CHUNK_TOOL_CALLS,
    emit_error,
)
from .channel import resolve_channel

logger = logging.getLogger(__name__)
_THOUGHT_SIG_PREFIX = "base64:"


def _sig_to_cv(thought_sig):
    if isinstance(thought_sig, bytes):
        return _THOUGHT_SIG_PREFIX + base64.b64encode(thought_sig).decode("ascii")
    return None


class GeminiProtocol:

    def __init__(self, ctx):
        self.messages = ctx.messages
        self.tools = ctx.tools
        self.prompt = ctx.prompt
        self.session = ctx.session

    def extract_grounding_info(self, chunk):
        gm = chunk.candidates[0].grounding_metadata
        if not gm or not gm.search_entry_point or not gm.grounding_chunks:
            return [], []
        import re
        keywords = [{"text": t, "url": h} for h, t in re.findall(r'<a[^>]*class="chip"[^>]*href="([^"]+)"[^>]*>([^<]+)</a>', gm.search_entry_point.rendered_content)]
        references = [{"title": c.web.title, "uri": c.web.uri} for c in gm.grounding_chunks]
        return keywords, references

    def format_grounding_info(self, keywords, references):
        return "\n\n---\n\n> 检索" + "、".join(f"[{k['text']}]({k['url']})" for k in keywords) + "后依据" + "、".join(f"[{r['title']}]({r['uri']})" for r in references) + "回答"

    def _usage(self, chunk, pricing: Callable = None):
        um = chunk.usage_metadata
        if not um:
            return {}
        in_toks = getattr(um, "prompt_token_count", 0) or 0
        cached = getattr(um, "cached_content_token_count", None)
        cr = int(cached) if cached is not None else 0
        out_toks = getattr(um, "candidates_token_count", None)
        if out_toks is None:
            out_toks = getattr(um, "candidates_token_count", 0) or 0
        return self._usage_values(in_toks, out_toks, cr, pricing)

    def _usage_values(self, in_toks: int, out_toks: int, cr: int, pricing: Callable = None) -> dict:
        """SDK chunk 与手写 SSE 共用的 usage 口径。"""
        usage = {"prompt_tokens": in_toks, "completion_tokens": out_toks, "cache_read_tokens": cr}
        if pricing:
            usage["cost_breakdown"] = pricing(in_toks, out_toks, cr)
        return usage

    def _stream_log(self, config, model_name, body, **kwargs):
        try:
            write_raw_stream_log(model=model_name, request_body=body, **kwargs)
        except Exception:
            pass

    def _need_web_search(self, prompt: str) -> bool:
        p = prompt.strip()
        return p.endswith("??") or p.endswith("？？")

    def _build_contents(self, config: dict):
        """messages → SDK Content 列表；SDK 与 v1internal 传输共用（后者 model_dump 成 dict）。"""
        return build_gemini_contents(
            self.messages,
            session_key=config.get("_thought_sig_session_key") or self.session or "default",
        )

    def _build_gen_config(self, config: dict):
        """构造 GenerateContentConfig；返回 (config, web_search)。"""
        gen_config = types.GenerateContentConfig()
        reasoning_config = config.get("reasoning", {})
        gen_config.thinking_config = types.ThinkingConfig(
            include_thoughts=True,
        ) if reasoning_config and reasoning_config.get("enabled") else types.ThinkingConfig(
            include_thoughts=False,
        )

        tools = convert_openai_tools_to_gemini(self.tools)
        if tools:
            gen_config.tools = tools

        web_search = config.get("use_web_search") or self._need_web_search(self.prompt)
        if web_search:
            gen_config.google_search_tool = types.Tool(google_search=types.GoogleSearch())
        return gen_config, web_search

    async def _generate_once(self, config: dict, api_key: str) -> AsyncIterator[Tuple[dict, str, dict]]:
        # 共享连接池（CLASH_PROXY_URL 分组）：复用 keep-alive 连接，避免每次建连；
        # 超时由 genai 内部控制（HttpOptions），共享 client 的默认超时仅兜底，不在此关闭。
        http_client = get_client(CLASH_PROXY_URL)
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(httpx_async_client=http_client))
        aclient = client.aio
        model_name = config.get("model_name", "")
        body = {"model": model_name}

        contents = self._build_contents(config)
        gen_config, _ = self._build_gen_config(config)
        session_key = config.get("_thought_sig_session_key") or self.session
        stream = config.get("stream", True)

        if stream:
            resp = await aclient.models.generate_content_stream(model=model_name, contents=contents, config=gen_config)
            async for chunk in resp:
                if not chunk.candidates:
                    continue
                cand = chunk.candidates[0]
                if not cand.content or not cand.content.parts:
                    continue
                usage = self._usage(chunk, config.get("pricing"))
                for part in cand.content.parts:
                    if part.thought:
                        yield chunk_to_event(part.text, CHUNK_REASONING, usage)
                    elif part.text:
                        yield chunk_to_event(part.text, CHUNK_CONTENT, usage)
                    elif part.function_call:
                        fc = part.function_call
                        tc_id = f"{fc.name}_{abs(hash(json.dumps(fc.args, sort_keys=True)))}"
                        if session_key:
                            store_thought_sig_for_gemini(session_key, tc_id, part.thought_signature)
                        tc = [{"id": tc_id, "type": "function", "function": {"name": fc.name, "arguments": json.dumps(fc.args)}, "thought_signature": _sig_to_cv(part.thought_signature)}]
                        yield chunk_to_event(tc, CHUNK_TOOL_CALLS, usage)
                    elif part.inline_data:
                        img_b64 = base64.b64encode(part.inline_data.data).decode()
                        yield chunk_to_event([{"image_url": {"url": f"data:{part.inline_data.mime_type};base64,{img_b64}"}}], CHUNK_IMAGES, usage)
        else:
            resp = await aclient.models.generate_content(model=model_name, contents=contents, config=gen_config)
            if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                for part in resp.candidates[0].content.parts:
                    u = self._usage(resp, config.get("pricing"))
                    if part.thought:
                        yield chunk_to_event(part.text, CHUNK_REASONING, u)
                    elif part.text:
                        yield chunk_to_event(part.text, CHUNK_CONTENT, u)
            else:
                u = self._usage(resp, config.get("pricing"))
                text = resp.text if hasattr(resp, "text") else ""
                yield chunk_to_event(text, CHUNK_CONTENT, u)

    async def generate(self, config: dict) -> AsyncIterator[Tuple[dict, str, dict]]:
        config = resolve_channel(config)
        async for item in self._generate_with_retry(config):
            yield item

    def _is_ssl_error(self, msg: str) -> bool:
        ml = msg.lower()
        keywords = ["ssl", "eof", "unexpectedeof", "protocol", "connection", "ssl.c"]
        return any(k in ml for k in keywords)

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
        body = {"model": model_name}

        for attempt in range(max_retries + 1):
            try:
                _key = config.get("api_key") or GEMINI_API_KEY
                async for item in self._generate_once(config, _key):
                    yield item
                return
            except ClientError as e:
                msg = str(e)
                logger.error("[chat_completions] Gemini ClientError: %s", msg, exc_info=True)
                self._stream_log(config, model_name, body, status_code=0, error_message=msg)

                if "FAILED_PRECONDITION" in msg and "location is not supported" in msg.lower():
                    if _sg_rotated:
                        raise
                    try:
                        from ..mihomo import rotate_sg_random
                        new_node = await asyncio.to_thread(rotate_sg_random)
                        _sg_rotated = True
                        logger.warning("Gemini 地区不支持，已 rotate_sg_random() 切换到 %s，重试", new_node)
                        continue
                    except Exception as rot_err:
                        logger.exception("rotate_sg_random() 失败: %s", rot_err)
                        for item in emit_error(f"API失败：地区不支持，且切换代理节点失败。\n\n{msg}"):
                            yield chunk_to_event(item[0], item[1], item[2])
                        return

                if self._is_ssl_error(msg) and attempt < max_retries:
                    await asyncio.sleep(retry_delay * (2 ** attempt))
                    continue

                for item in emit_error(self._gemini_error_message(msg)):
                    yield chunk_to_event(item[0], item[1], item[2])
                return
            except Exception as e:
                msg = str(e)
                if isinstance(e, asyncio.CancelledError):
                    raise
                if self._is_ssl_error(msg) and attempt < max_retries:
                    await asyncio.sleep(retry_delay * (2 ** attempt))
                    continue
                logger.error("[chat_completions] Gemini 上游异常: %s", e, exc_info=True)
                self._stream_log(config, model_name, body, status_code=0, raw_events=[], error_message=msg)
                for item in emit_error(f"服务器内部错误：{str(e)}"):
                    yield chunk_to_event(item[0], item[1], item[2])
                return


# ── Antigravity（Cloud Code v1internal）传输 ─────────────────────────────────
# 与 SDK 传输共用 GeminiProtocol 的消息/tools/thinking/usage/错误处理，只覆盖
# _generate_once：把 SDK 的 proto-JSON 请求包成 v1internal envelope，手写 SSE 解析。
DAILY_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com"
INTERNAL_STREAM_PATH = "/v1internal:streamGenerateContent?alt=sse"
ANTIGRAVITY_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
ANTIGRAVITY_CLIENT_ID = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
ANTIGRAVITY_CLIENT_SECRET = "***REMOVED***"
ANTIGRAVITY_DEFAULT_USER_AGENT = (
    "antigravity/cli/1.5.18 (aidev_client; os_type=linux; arch=amd64; "
    "cl=1030252320; auth_method=consumer)"
)
ANTIGRAVITY_AUTH_DIR = "~/.cli-proxy-api/auths"
ANTIGRAVITY_GZIP_MIN_BYTES = 1024
_ANTIGRAVITY_TOKEN_SKEW = 120
_ANTIGRAVITY_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)
_antigravity_token_cache: dict = {}
_antigravity_token_lock = asyncio.Lock()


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


def _dump_content(content) -> dict:
    """SDK Content → proto-JSON dict；thoughtSignature 的 bytes 转 base64（pydantic 不会）。"""
    dumped = content.model_dump(exclude_none=True, by_alias=True)
    # SDK 把 functionResponse 放在 role="function"；Antigravity 只认 user/model。
    if dumped.get("role") == "function":
        dumped["role"] = "user"
    for part in dumped.get("parts") or []:
        signature = part.get("thoughtSignature")
        if isinstance(signature, bytes):
            part["thoughtSignature"] = base64.b64encode(signature).decode("ascii")
    return dumped


class GeminiInternalProtocol(GeminiProtocol):
    """Antigravity 直连传输：协议语义全部继承 GeminiProtocol，只覆盖 HTTP 发送与 SSE 解析。"""

    def _usage_dict(self, meta: dict, pricing: Callable = None) -> dict:
        if not meta:
            return {}
        return self._usage_values(
            int(meta.get("promptTokenCount") or 0),
            int(meta.get("candidatesTokenCount") or 0),
            int(meta.get("cachedContentTokenCount") or 0),
            pricing,
        )

    def _internal_payload(self, config: dict, model_name: str) -> dict:
        contents = self._build_contents(config)
        gen_config, _ = self._build_gen_config(config)
        request = {
            "contents": [_dump_content(c) for c in contents],
            "sessionId": self.session or str(int(time.time() * 1000)),
        }
        tools = list(gen_config.tools or [])
        google_search_tool = getattr(gen_config, "google_search_tool", None)
        if google_search_tool:
            tools.append(google_search_tool)
        if tools:
            request["tools"] = [t.model_dump(exclude_none=True, by_alias=True) for t in tools]
            request["toolConfig"] = {"functionCallingConfig": {"mode": "VALIDATED"}}
        if gen_config.thinking_config:
            request["generationConfig"] = {
                "thinkingConfig": gen_config.thinking_config.model_dump(exclude_none=True, by_alias=True),
            }
        now_ms = int(time.time() * 1000)
        return {
            "model": model_name,
            "project": str(config.get("project_id") or "aicode-consumers"),
            "requestType": "agent",
            "userAgent": "antigravity",
            "requestId": f"agent/{uuid.uuid4()}/{now_ms}/{uuid.uuid4()}/1",
            "request": request,
        }

    @staticmethod
    def _encode_body(payload: dict) -> Tuple[bytes, bool]:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) < ANTIGRAVITY_GZIP_MIN_BYTES:
            return raw, False
        return gzip.compress(raw, compresslevel=1), True

    async def _generate_once(self, config: dict, api_key: str) -> AsyncIterator[Tuple[dict, str, dict]]:
        model_name = config.get("model_name", "")
        base_url = (config.get("base_url") or DAILY_ENDPOINT).rstrip("/")
        upstream_url = f"{base_url}{config.get('path') or INTERNAL_STREAM_PATH}"
        proxy = config.get("proxy")
        if proxy is None:
            proxy = CLASH_PROXY_URL
        token, user_agent = await _antigravity_access_token(proxy)
        if not token:
            for item in emit_error(
                "API调用失败：Antigravity 凭证不可用（检查 ANTIGRAVITY_AUTH_FILE 或 CPA auth 目录）"
            ):
                yield chunk_to_event(item[0], item[1], item[2])
            return

        payload = self._internal_payload(config, model_name)
        body, compressed = self._encode_body(payload)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": user_agent,
        }
        if compressed:
            headers["Content-Encoding"] = "gzip"

        session_key = config.get("_thought_sig_session_key") or self.session or "default"
        usage: dict = {}
        try:
            async with get_client(proxy).stream(
                "POST", upstream_url, headers=headers, content=body, timeout=_ANTIGRAVITY_TIMEOUT,
            ) as resp:
                if resp.status_code != 200:
                    err_body = (await resp.aread())[:2000].decode("utf-8", "replace")
                    logger.error("antigravity API error (%s): %s", resp.status_code, err_body[:300])
                    self._stream_log(config, model_name, payload, status_code=resp.status_code,
                                     raw_events=[{"raw": err_body}], error_message=err_body[:500])
                    for item in emit_error(self._gemini_error_message(
                        f"Antigravity {resp.status_code}: {err_body[:300]}"
                    )):
                        yield chunk_to_event(item[0], item[1], item[2])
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
                    response = chunk.get("response") or {}
                    usage = self._usage_dict(response.get("usageMetadata"), config.get("pricing")) or usage
                    for cand in response.get("candidates") or []:
                        content = cand.get("content") or {}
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
                                yield chunk_to_event(tc, CHUNK_TOOL_CALLS, usage)
                            elif part.get("text"):
                                if part.get("thought"):
                                    yield chunk_to_event(part["text"], CHUNK_REASONING, usage)
                                else:
                                    yield chunk_to_event(part["text"], CHUNK_CONTENT, usage)
                            elif part.get("inlineData"):
                                inline = part["inlineData"]
                                img_b64 = inline.get("data") or ""
                                mime = inline.get("mimeType") or "image/png"
                                yield chunk_to_event(
                                    [{"image_url": {"url": f"data:{mime};base64,{img_b64}"}}],
                                    CHUNK_IMAGES, usage,
                                )
                            if signature and not part.get("functionCall"):
                                pending_signature = signature
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("antigravity: stream failed: %s", exc)
            for item in emit_error(f"服务器内部错误：{exc}"):
                yield chunk_to_event(item[0], item[1], item[2])


# 兼容别名（PROP-070）
GeminiProvider = GeminiProtocol
GeminiInternalProvider = GeminiInternalProtocol
