import asyncio, json, logging, time, base64, io
from typing import AsyncIterator, Tuple, Callable
from PIL import Image
import httpx
from google import genai
from google.genai import types
from google.genai.errors import ClientError

from ..settings import GEMINI_API_KEY, USD_TO_CNY_EXCHANGE_RATE, VERTEXAI_CONFIG, DEBUG, CLASH_PROXY_URL
from ..messages import build_gemini_contents, convert_openai_tools_to_gemini, store_thought_sig_for_gemini
from ..logging.stream_log import write_async as write_raw_stream_log
from .base import emit_error, CHUNK_CONTENT, CHUNK_REASONING, CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_IMAGES, CHUNK_GENERATION_ID
from .channel import resolve_channel

logger = logging.getLogger(__name__)
_THOUGHT_SIG_PREFIX = "base64:"


def _sig_to_cv(thought_sig):
    if isinstance(thought_sig, bytes):
        return _THOUGHT_SIG_PREFIX + base64.b64encode(thought_sig).decode("ascii")
    return None


class GeminiProtocol:

    def __init__(self, messages: list, tools: list, prompt: str):
        self.messages = messages
        self.tools = tools
        self.prompt = prompt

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

    async def _generate_once(self, config: dict, api_key: str) -> AsyncIterator[Tuple[dict, str, dict]]:
        http_client = httpx.AsyncClient(proxy=CLASH_PROXY_URL, timeout=httpx.Timeout(300.0, connect=30.0))
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(httpx_async_client=http_client))
        aclient = client.aio
        model_name = config.get("model_name", "")
        body = {"model": model_name}

        session_key = config.get("_thought_sig_session_key")
        contents = build_gemini_contents(self.messages, session_key=session_key)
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

        stream = config.get("stream", True)
        web_search = config.get("use_web_search") or self._need_web_search(self.prompt)
        if web_search:
            gen_config.google_search_tool = types.Tool(google_search=types.GoogleSearch())

        try:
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
                            yield (part.text, CHUNK_REASONING, usage)
                        elif part.text:
                            yield (part.text, CHUNK_CONTENT, usage)
                        elif part.function_call:
                            fc = part.function_call
                            tc_id = f"{fc.name}_{abs(hash(json.dumps(fc.args, sort_keys=True)))}"
                            if session_key:
                                store_thought_sig_for_gemini(session_key, tc_id, part.thought_signature)
                            tc = [{"id": tc_id, "type": "function", "function": {"name": fc.name, "arguments": json.dumps(fc.args)}, "thought_signature": _sig_to_cv(part.thought_signature)}]
                            yield (tc, CHUNK_TOOL_CALLS, usage)
                        elif part.inline_data:
                            img_b64 = base64.b64encode(part.inline_data.data).decode()
                            yield ([{"image_url": {"url": f"data:{part.inline_data.mime_type};base64,{img_b64}"}}], CHUNK_IMAGES, usage)
            else:
                resp = await aclient.models.generate_content(model=model_name, contents=contents, config=gen_config)
                if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                    for part in resp.candidates[0].content.parts:
                        u = self._usage(resp, config.get("pricing"))
                        if part.thought:
                            yield (part.text, CHUNK_REASONING, u)
                        elif part.text:
                            yield (part.text, CHUNK_CONTENT, u)
                else:
                    u = self._usage(resp, config.get("pricing"))
                    text = resp.text if hasattr(resp, "text") else ""
                    yield (text, CHUNK_CONTENT, u)
        finally:
            await http_client.aclose()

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
                self._stream_log(config, model_name, body, status_code=0, raw_events=[], error_message=msg)
                for item in emit_error(f"服务器内部错误：{str(e)}"):
                    yield item
                return


# 兼容别名（PROP-070）
GeminiProvider = GeminiProtocol
