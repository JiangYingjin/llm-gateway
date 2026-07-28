import base64, io, json, logging, sys, threading, time
from typing import List, Dict, Iterator, Tuple, Any, NamedTuple
from starlette.responses import Response
from PIL import Image

from .config import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias, CHAT_COMPLETIONS_DEBUG
from .response import ChatResponse, _normalize_usage
from .messages import extract_prompt_from_messages
from .logging.usage import write_async as write_usage_log, gen_request_id
from .logging.completions import write_async as write_chat_log_mongo
from .storage.images import save_async as save_images
from .providers import ArkProvider, GeminiProvider, OpenRouterProvider
from .providers._provider_base import (
    CHUNK_CONTENT, CHUNK_REASONING, CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_IMAGES, CHUNK_GENERATION_ID,
)
from ._env import USERNAME, JYJ_API_KEY

_PROVIDER_CLASSES = {"openrouter": OpenRouterProvider, "gemini": GeminiProvider, "ark": ArkProvider}
logger = logging.getLogger(__name__)


class GenResult(NamedTuple):
    content: str = ""
    reasoning: str = ""
    usage: dict | None = None
    elapsed: float = 0.0
    ttft: float = 0.0
    tool_calls: list = []
    images: list = []


class StreamWithClose:
    __slots__ = ("_gen", "_context")
    def __init__(self, gen: Iterator, context: dict):
        self._gen = gen; self._context = context
    def __iter__(self): return self
    def __next__(self): return next(self._gen)
    def close(self) -> None:
        self._context["cancel"].set()
        resp = self._context.get("resp")
        if resp is not None:
            try: resp.close()
            except Exception: pass
        if hasattr(self._gen, "close"): self._gen.close()


def _extract_images_metadata(images: list) -> list:
    meta = []
    for img in images:
        if not isinstance(img, dict): continue
        iu = img.get("image_url") or {}
        url = iu.get("url", "")
        if url.startswith("data:"):
            fmt = url.split(";", 1)[0].split("/")[-1] if ";" in url else "png"
            size_approx = len(url); w, h = None, None
            try:
                _, b64 = url.split(",", 1)
                raw = base64.b64decode(b64)
                pil_img = Image.open(io.BytesIO(raw)); w, h = pil_img.size
            except Exception: pass
            meta.append({"format": fmt, "size_chars": size_approx, "has_base64": True, "width": w, "height": h})
        else:
            meta.append({"url": url, "has_base64": False})
    return meta


class ChatCompletions:

    def __init__(self, request):
        self._parse_request(request)
        self._validate_auth()
        self.response = ChatResponse()

    def _parse_request(self, request):
        self.data = json.loads(request.body)
        if CHAT_COMPLETIONS_DEBUG:
            _preview = json.dumps(self.data, ensure_ascii=False)
            if len(_preview) > 8000: _preview = _preview[:8000] + "...(truncated)"
            logger.info("[chat_completions_debug] request body: %s", _preview)
            print(f"[chat_completions_debug] request body: {_preview}", file=sys.stderr)
        self.auth_key = request.headers.get("Authorization") or request.META.get("HTTP_AUTHORIZATION") or ""
        self._openrouter_attribution_headers = {}
        referer = request.headers.get("HTTP-Referer") or request.headers.get("Referer") or request.META.get("HTTP_REFERER")
        if referer: self._openrouter_attribution_headers["HTTP-Referer"] = referer
        for h in ("X-OpenRouter-Title", "X-OpenRouter-Categories"):
            v = request.headers.get(h)
            if v: self._openrouter_attribution_headers[h] = v
        _title = self._openrouter_attribution_headers.get("X-OpenRouter-Title", "").lower()
        if _title not in ("jchat",): self._openrouter_attribution_headers = {}
        self._apply_data()

    @classmethod
    def from_body(cls, data: dict, auth_header: str = ""):
        inst = cls.__new__(cls)
        inst.data = data; inst.auth_key = auth_header or ""
        inst._openrouter_attribution_headers = {}
        inst._apply_data(); inst._validate_auth(); inst.response = ChatResponse()
        return inst

    def _apply_data(self):
        self.messages: List[Dict] = self.data.get("messages", [])
        self.tools = self.data.get("tools", []); self.tool_choice = self.data.get("tool_choice", "auto")
        self.prompt = extract_prompt_from_messages(self.messages)
        _uid = self.data.get("user_id") or self.data.get("mem0_user_id")
        _uid = str(_uid).strip() if _uid else None
        self.log_user_id = _uid; self.session_type = self.data.get("session_type")
        self.use_memory = self.data.get("use_memory") is True
        self.mem0_user_id = _uid if (self.use_memory and _uid) else None
        self.stream = self.data.get("stream", True)
        self._req_model = (self.data.get("model") or "").strip()
        _sid = self.data.get("session_id")
        self.jchat_session_id = (_sid and str(_sid).strip()) or None

    def _validate_auth(self):
        model_key = self._req_model.split("/", 1)[1] if "/" in self._req_model else self._req_model
        if model_key == "agent":
            if self.auth_key != f"Bearer {JYJ_API_KEY}": raise ValueError("无效的授权密钥")
        else:
            allowed = (f"Bearer sk-{USERNAME}", f"Bearer {JYJ_API_KEY}")
            if self.auth_key not in allowed: raise ValueError("无效的授权密钥")

    def _requires_web_search(self, prompt: str) -> bool:
        _prompt = prompt.strip(); return _prompt.endswith("??") or _prompt.endswith("？？")

    def _extract_request_params(self) -> dict:
        params = {}
        if "max_tokens" in self.data: params["max_tokens"] = self.data["max_tokens"]
        if "temperature" in self.data: params["temperature"] = self.data["temperature"]
        if "modalities" in self.data and isinstance(self.data["modalities"], list): params["modalities"] = self.data["modalities"]
        if "reasoning" in self.data and isinstance(self.data["reasoning"], dict): params["reasoning"] = self.data["reasoning"]
        if "workspace" in self.data and self.data["workspace"]:
            w = self.data["workspace"]; params["workspace"] = w.strip() if isinstance(w, str) else str(w)
        if "home" in self.data and self.data["home"]:
            h = self.data["home"]; params["home"] = h.strip() if isinstance(h, str) else str(h)
        return params

    def _after_generation(self, request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id, last_user_content, full_assistant, log_type=""):
        if usage and usage.get("prompt_tokens") is not None:
            cb = usage.get("cost_breakdown") or {}
            comp = usage.get("completion_tokens", 0) or 0
            cost_prompt_usd = cb.get("input_usd", 0) + cb.get("cache_read_usd", 0)
            try:
                image_tokens = (usage.get("completion_tokens_details") or {}).get("image_tokens", 0) or 0
                _lt = "image_generation" if image_tokens > 0 else ""
                write_usage_log(model_name=log_model, prompt_tokens=usage["prompt_tokens"], completion_tokens=comp,
                                ttft=ttft, elapsed_time=elapsed, tps=tps, cost_usd=cb.get("total_usd", 0),
                                cost_prompt_usd=cost_prompt_usd, cost_completion_usd=cb.get("completion_usd", 0),
                                request_id=request_id, cache_read_tokens=usage.get("cache_read_tokens", 0), log_type=_lt)
            except Exception as e: logging.warning("usage_log.write failed: %s", e)
        if mem0_user_id and last_user_content and full_assistant:
            try:
                from .memory import add_memory
                add_memory([{"role": "user", "content": last_user_content}, {"role": "assistant", "content": full_assistant}], user_id=mem0_user_id)
            except Exception as e: logger.warning("add_memory failed: %s", e, exc_info=True)

    def _finalize_and_log(self, request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id, last_user_content,
                          full_assistant, collected_images, tool_calls_list, full_reasoning="",
                          *, provider_name="", preset="", generation_id=None):
        self._after_generation(request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id, last_user_content, full_assistant)
        _img_meta = _extract_images_metadata(collected_images)
        write_chat_log_mongo(request_id=request_id, model=log_model, request_body=self.data,
                             response_content=full_assistant, response_reasoning=full_reasoning,
                             response_usage=_normalize_usage(usage), response_tool_calls=tool_calls_list,
                             response_images=_img_meta, elapsed=elapsed, ttft=ttft, status="ok",
                             provider=provider_name or None, preset=preset or None, user_id=self.log_user_id,
                             generation_id=generation_id)
        if collected_images: save_images(request_id, collected_images)

    def _generate_and_log(self, provider, config, request_model="", mem0_user_id=None, last_user_content=None, stream=True, *, provider_name="", preset="") -> Response:
        start_time = time.time(); request_id = gen_request_id()
        try: config["_request_id"] = request_id
        except Exception: pass
        if isinstance(provider, GeminiProvider):
            sk = self.jchat_session_id or self.log_user_id
            if not sk and self.messages:
                first_user = next((m for m in self.messages if m.get("role") == "user"), None)
                if first_user:
                    _c = first_user.get("content") or ""
                    _raw = _c if isinstance(_c, str) else json.dumps(_c, sort_keys=True)
                    sk = f"msg_{hash(_raw) & 0x7FFFFFFF}"
            if sk: config["_thought_sig_session_key"] = str(sk)
        last_usage = None; ttft_s = None; _generation_id = ""
        log_model = request_model or config.get("model_name") or config.get("openrouter_model_name") or ""
        if log_model.endswith(":or"): log_model = log_model[:-3]

        def gen(do_stream):
            nonlocal last_usage, ttft_s, _generation_id
            collected_content = []; collected_reasoning = []; tool_calls_list = []; collected_images = []; _seen_tc_delta = False
            try:
                for chunk in provider.generate(config):
                    if ttft_s is None: ttft_s = round(max(0.0, time.time() - start_time), 3)
                    if len(chunk) >= 3 and chunk[2]: last_usage = chunk[2]
                    if len(chunk) >= 2:
                        typ, val = chunk[1], chunk[0] if len(chunk) >= 2 else None
                        if typ == CHUNK_CONTENT and val: collected_content.append(str(val))
                        elif typ == CHUNK_REASONING and val: collected_reasoning.append(str(val))
                        elif typ == CHUNK_TOOL_CALLS and val:
                            (tool_calls_list.extend(val) if isinstance(val, list) else tool_calls_list.append(val))
                            if do_stream and not _seen_tc_delta: yield chunk
                        elif typ == CHUNK_TOOL_CALL_DELTA and val:
                            _seen_tc_delta = True
                            if do_stream: yield chunk
                        elif typ == CHUNK_IMAGES and val:
                            (collected_images.extend(val) if isinstance(val, list) else collected_images.append(val))
                        elif typ == CHUNK_GENERATION_ID and val: _generation_id = val
                        if do_stream and typ not in (CHUNK_TOOL_CALL_DELTA, CHUNK_TOOL_CALLS): yield chunk
            except Exception as e:
                _ee = round(max(0.0, time.time() - start_time), 3)
                _te = round(ttft_s, 3) if ttft_s is not None else None
                write_chat_log_mongo(request_id=request_id, model=log_model, request_body=self.data, response_content="",
                                     response_usage=None, response_tool_calls=None, elapsed=_ee, ttft=_te,
                                     status="error", provider=provider_name or None, preset=preset or None,
                                     error_message=str(e), user_id=self.log_user_id)
                raise
            _usage, _elapsed = last_usage, round(max(0.0, time.time() - start_time), 3)
            _ttft = ttft_s if ttft_s is not None else 0.0
            _full, _reasoning = "".join(collected_content).strip(), "".join(collected_reasoning).strip()
            if do_stream:
                comp = (_usage or {}).get("completion_tokens", 0) or 0
                gt = _elapsed - _ttft; tps = round(comp / gt, 3) if gt >= 0.1 and comp else None
                def _after_stream():
                    self._finalize_and_log(request_id, log_model, _usage, _elapsed, _ttft, tps, mem0_user_id,
                                           last_user_content, _full, collected_images, tool_calls_list, _reasoning,
                                           provider_name=provider_name, preset=preset, generation_id=_generation_id or None)
                threading.Thread(target=_after_stream, daemon=False).start()
            else:
                return GenResult(content=_full, reasoning=_reasoning, usage=_usage, elapsed=_elapsed, ttft=_ttft,
                                 tool_calls=tool_calls_list, images=collected_images)

        if stream:
            context = {"cancel": threading.Event(), "resp": None}
            config["_stream_cancel_context"] = context
            resp = self.response.stream(StreamWithClose(gen(True), context))
            resp.headers["X-Request-Id"] = request_id
            return resp
        it = gen(False); chunks = []; result = None
        try:
            while True: c = next(it); chunks.append(c)
        except StopIteration as e: result = e.value
        if result is None: result = GenResult()
        self._finalize_and_log(request_id, log_model, result.usage, result.elapsed, result.ttft, None, mem0_user_id,
                               last_user_content, result.content, result.images, result.tool_calls, result.reasoning,
                               provider_name=provider_name, preset=preset, generation_id=_generation_id or None)
        resp = self.response.json_response(result.content, result.usage, result.tool_calls, request_id,
                                           images=result.images, generation_id=_generation_id or None)
        resp.headers["X-Request-Id"] = request_id
        return resp

    def _create_provider(self, provider_name, messages_to_use, config):
        cls = _PROVIDER_CLASSES.get(provider_name)
        if not cls: raise ValueError(f"Invalid provider: {provider_name}")
        if provider_name == "openrouter":
            return cls(messages_to_use, self.tools, self.tool_choice, attribution_headers=self._openrouter_attribution_headers)
        if provider_name == "gemini":
            return cls(messages_to_use, self.tools, self.prompt)
        return cls(messages_to_use, self.tools, self.tool_choice)

    def _route_request(self, messages_to_use, use_web_search, request_params) -> tuple:
        _req = self._req_model
        if "/" not in _req: return self._route_simple(_req, messages_to_use, use_web_search, request_params)
        first_part, second_part = _req.split("/", 1)
        if "jyj.cx" in first_part.lower(): return self._route_jyjcx(second_part, messages_to_use, use_web_search, request_params)
        config = {"model_name": _req}; config.update(request_params)
        return OpenRouterProvider(messages_to_use, self.tools, self.tool_choice), config, "openrouter", ""

    def _route_simple(self, raw_model, messages_to_use, use_web_search, request_params) -> tuple:
        aliased = resolve_alias(raw_model)
        config_key = aliased if aliased in MODEL_CONFIGS else (raw_model if raw_model in MODEL_CONFIGS else None)
        if config_key:
            config = MODEL_CONFIGS[config_key].copy(); config.update(request_params)
            pn = config.get("provider", "openrouter"); preset = config_key
        elif "gemini" in raw_model.lower():
            config = {"model_name": raw_model}; config.update(request_params)
            return GeminiProvider(messages_to_use, self.tools, self.prompt), config, "gemini", ""
        else:
            config = {"model_name": raw_model}; config.update(request_params); pn = "openrouter"; preset = ""
        return self._create_provider(pn, messages_to_use, config), config, pn, preset

    def _route_jyjcx(self, model_key, messages_to_use, use_web_search, request_params) -> tuple:
        model_key = resolve_alias(model_key) or model_key
        if model_key not in MODEL_CONFIGS: model_key = "flash"
        config = MODEL_CONFIGS.get(model_key, {}).copy(); config.update(request_params)
        pn = config.get("provider", "")
        _msg = f"[chat_completions] jyj.cx preset: model_key={model_key} provider={pn} model_name={config.get('model_name') or config.get('openrouter_model_name')}"
        logger.info("%s", _msg)
        if CHAT_COMPLETIONS_DEBUG: print(_msg, file=sys.stderr)
        if use_web_search and pn != "ark": return GeminiProvider(messages_to_use, self.tools, self.prompt), config, pn, model_key
        if use_web_search and pn == "ark": config["use_web_search"] = True
        return self._create_provider(pn, messages_to_use, config), config, pn, model_key

    def process(self) -> Response:
        _req_model = self._req_model; use_web_search = self._requires_web_search(self.prompt)
        request_params = self._extract_request_params(); messages_to_use = self.messages
        try:
            if self.mem0_user_id:
                from .memory import build_messages_with_memory
                messages_to_use = build_messages_with_memory(self.messages, self.mem0_user_id, self.prompt)
            last_user_content = extract_prompt_from_messages(self.messages)
            provider, config, provider_name, preset = self._route_request(messages_to_use, use_web_search, request_params)
            return self._generate_and_log(provider, config, request_model=_req_model, mem0_user_id=self.mem0_user_id,
                                          last_user_content=last_user_content, stream=self.stream,
                                          provider_name=provider_name, preset=preset)
        except Exception as e:
            _rid = gen_request_id()
            write_chat_log_mongo(request_id=_rid, model=_req_model, request_body=self.data, response_content="",
                                 response_usage=None, response_tool_calls=None, elapsed=0.0, ttft=None,
                                 status="error", error_message=str(e), user_id=self.log_user_id)
            raise
