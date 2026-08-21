import asyncio, base64, io, json, logging, queue, sys, threading, time
from typing import List, Dict, Iterator, Tuple, Any, NamedTuple
from starlette.responses import Response
from PIL import Image

from .settings import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias, resolve_leaf_model, CHAT_COMPLETIONS_DEBUG
from .providers.channel import CHANNELS
from .settings import ARK_CODING_BASE_URL, ARK_JIANGYJ_API_KEY, OPENCODE_BASE_URL
from .response import ChatResponse, normalize_usage
from .messages import extract_prompt_from_messages
from .logging.usage import write_async as write_usage_log, gen_request_id
from .logging.completions import write_async as write_chat_log_mongo
from .storage.images import save_async as save_images
from .providers import GeminiProtocol, OpenAIChatProtocol, OpenAIResponsesProtocol
from .providers.base import (
    CHUNK_CONTENT, CHUNK_REASONING, CHUNK_TOOL_CALLS, CHUNK_TOOL_CALL_DELTA, CHUNK_IMAGES, CHUNK_GENERATION_ID,
    CHUNK_UPSTREAM_ERROR,
)
from .affinity import set as affinity_set, weak_affinity_key
from .upstream_health import is_healthy as up_is_healthy, mark_failure as up_mark_failure
from .upstream_health import mark_success as up_mark_success
from .routing import choose, score
from .failover import notify_failover, notify_all_down
from .secrets import USERNAME, JYJ_API_KEY, OPENCODE_API_KEY


class FailoverError(RuntimeError):
    """非流式请求上游失败，需 failover 到下一个候选。"""

_PROVIDER_CLASSES = {
    "openai-chat": OpenAIChatProtocol,          # PROP-070 协议名
    "openai-chat-completions": OpenAIChatProtocol,   # 旧 provider 名兼容
    "gemini": GeminiProtocol,
    "openai-responses": OpenAIResponsesProtocol,
}
# 兜底 provider：模型配置既无 upstreams 候选、又未显式写 provider 时使用。
# openai-chat-completions = 通用 OpenAI chat/completions 实现（默认连 OpenRouter 端点），
# 覆盖旧 openrouter 兜底的全部行为。
DEFAULT_PROVIDER = "openai-chat-completions"
logger = logging.getLogger(__name__)


class GenResult(NamedTuple):
    content: str = ""
    reasoning: str = ""
    usage: dict | None = None
    elapsed: float = 0.0
    ttft: float = 0.0
    tool_calls: list = []
    images: list = []
    upstream_id: str = ""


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
            # requests 坑：resp.close() 只释放连接，不会中断正在阻塞的 iter_lines；
            # 必须同时关 raw（底层 io），iter_lines 才会立即抛异常让 producer 退出。
            raw = getattr(resp, "raw", None)
            if raw is not None:
                try: raw.close()
                except Exception: pass
        # 注意：不调用 self._gen.close()——同步生成器若阻塞在 provider 的 SDK 迭代
        # （如 httpx recv），close() 的 GeneratorExit 无法注入，会阻塞到上游产出下一
        # chunk 才返回，导致在 pump 的 finally（event loop 上下文）里卡死整个 loop。
        # 生成器终止交给 producer 线程内的 provider cancel_check（下一 chunk 时
        # resp.close() 提前关流）与 stop 轮询兜底。


_STREAM_QUEUE_MAXSIZE = 64
_STREAM_DONE = object()


class _StreamQueueError:
    __slots__ = ("exc",)
    def __init__(self, exc): self.exc = exc


def _sync_gen_to_async(sync_iter, *, maxsize=_STREAM_QUEUE_MAXSIZE):
    """把同步生成器搬到线程池持续产出，经 queue 桥接回 async 侧。

    注意：这是普通函数（非 async def），调用直接返回 async 生成器对象；
    loop 在 pump 首次迭代（event loop 上下文）时才获取。
    - producer 线程跑在 loop 的 default executor（与 run_in_threadpool 同池，2 worker × N 线程）。
    - queue 满时 producer 阻塞（背压），并以 0.1s 轮询 stop 事件，支持客户端断开快速退出。
    - 客户端断开/正常结束：pump 的 finally set stop + 调 sync_iter.close()
      （StreamWithClose → cancel event → provider cancel_check 提前关流），再限时 drain，
      保证 producer 线程不会卡在 queue.put 上泄漏。
    """
    q = queue.Queue(maxsize=maxsize)
    stop = threading.Event()

    def producer(loop, wakeup):
        try:
            for chunk in sync_iter:
                if stop.is_set():
                    # drain 模式：客户端已断开，继续驱动生成器（丢弃 chunk），
                    # 让 cancel/resp.close 生效后 provider 自然结束——绝不能直接 break
                    # 丢弃生成器，否则 provider 内部线程（如 openai_chat 的 queue+thread）
                    # 会因无人消费而卡死在 put 上（死锁残留线程）。
                    continue
                while True:
                    try:
                        q.put(chunk, timeout=0.1)
                        break
                    except queue.Full:
                        if stop.is_set():
                            break
                # 关键：每次放入后必须唤醒 pump。否则 pump 首次 get_nowait 为空时
                # 已 clear+wait，producer 后续 put 不再唤醒 → pump 永远挂起 → queue
                # 积满 → producer 阻塞在 put → 整条流死锁（上游首字越快越易触发）。
                loop.call_soon_threadsafe(wakeup.set)
        except BaseException as e:
            logger.warning("[stream-bridge] producer 异常: %s", e)
            try:
                q.put_nowait(_StreamQueueError(e))
            except queue.Full:
                pass
        finally:
            try:
                q.put_nowait(_STREAM_DONE)
            except queue.Full:
                pass
            loop.call_soon_threadsafe(wakeup.set)

    async def pump():
        loop = asyncio.get_running_loop()
        wakeup = asyncio.Event()
        loop.run_in_executor(None, producer, loop, wakeup)
        try:
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    wakeup.clear()
                    if q.empty():
                        await wakeup.wait()
                    continue
                if item is _STREAM_DONE:
                    return
                if isinstance(item, _StreamQueueError):
                    raise item.exc
                yield item
        finally:
            stop.set()
            close = getattr(sync_iter, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
            # 限时 drain：抽空 queue 直到 producer 放 DONE（或超时），
            # 保证 producer 不会卡在 q.put 上（背压时它轮询 stop 会退出）。
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    if time.monotonic() > deadline:
                        break
                    await asyncio.sleep(0.01)
                    continue
                if item is _STREAM_DONE:
                    break
                if time.monotonic() > deadline:
                    break

    return pump()


def _extract_images_metadata(images: list) -> list:
    meta = []
    for img in images:
        if not isinstance(img, dict): continue
        iu = img.get("image_url") or {}
        url = iu.get("url", "")
        if url.startswith("data:"):
            fmt = url.split(";", 1)[0].split("/")[-1] if ";" in url else "png"
            sa = len(url); w, h = None, None
            try:
                _, b64 = url.split(",", 1)
                raw = base64.b64decode(b64)
                pil = Image.open(io.BytesIO(raw)); w, h = pil.size
            except Exception: pass
            meta.append({"format": fmt, "size_chars": sa, "has_base64": True, "width": w, "height": h})
        else:
            meta.append({"url": url, "has_base64": False})
    return meta


class ChatCompletions:

    def __init__(self, request):
        self.data = json.loads(request.body)
        self.auth_key = request.headers.get("Authorization") or ""
        self._openrouter_attribution_headers = {}
        ref = request.headers.get("HTTP-Referer") or request.headers.get("Referer") or ""
        if ref: self._openrouter_attribution_headers["HTTP-Referer"] = ref
        for h in ("X-OpenRouter-Title", "X-OpenRouter-Categories"):
            v = request.headers.get(h)
            if v: self._openrouter_attribution_headers[h] = v
        t = self._openrouter_attribution_headers.get("X-OpenRouter-Title", "").lower()
        if t not in ("jchat",): self._openrouter_attribution_headers = {}
        self._apply_data(); self._validate_auth()
        self.response = ChatResponse()

    def _parse_request(self, request):
        self.data = json.loads(request.body)
        if CHAT_COMPLETIONS_DEBUG:
            _p = json.dumps(self.data, ensure_ascii=False)
            if len(_p) > 8000: _p = _p[:8000] + "..."
            logger.info("[chat_completions_debug] request: %s", _p); print(_p, file=sys.stderr)
        self.auth_key = request.headers.get("Authorization") or request.META.get("HTTP_AUTHORIZATION") or ""
        self._openrouter_attribution_headers = {}
        ref = request.headers.get("HTTP-Referer") or request.headers.get("Referer") or request.META.get("HTTP_REFERER")
        if ref: self._openrouter_attribution_headers["HTTP-Referer"] = ref
        for h in ("X-OpenRouter-Title", "X-OpenRouter-Categories"):
            v = request.headers.get(h)
            if v: self._openrouter_attribution_headers[h] = v
        t = self._openrouter_attribution_headers.get("X-OpenRouter-Title", "").lower()
        if t not in ("jchat",): self._openrouter_attribution_headers = {}
        self._apply_data()

    @classmethod
    def from_body(cls, data: dict, auth_header: str = ""):
        inst = cls.__new__(cls)
        inst.data = data; inst.auth_key = auth_header or ""
        inst._openrouter_attribution_headers = {}
        inst._apply_data(); inst._validate_auth(); inst.response = ChatResponse()
        return inst

    def _apply_data(self):
        self.messages = self.data.get("messages", [])
        self.tools = self.data.get("tools", []); self.tool_choice = self.data.get("tool_choice", "auto")
        self.prompt = extract_prompt_from_messages(self.messages)
        uid = str(self.data.get("user_id") or self.data.get("mem0_user_id") or "").strip() or None
        self.log_user_id = uid; self.session_type = self.data.get("session_type")
        self.use_memory = self.data.get("use_memory") is True
        self.mem0_user_id = uid if (self.use_memory and uid) else None
        self.stream = self.data.get("stream", True)
        self._req_model = (self.data.get("model") or "").strip()
        sid = self.data.get("session_id"); self.jchat_session_id = (str(sid).strip() if sid else None) or None

    def _validate_auth(self):
        mk = self._req_model.split("/", 1)[1] if "/" in self._req_model else self._req_model
        if mk == "agent":
            if self.auth_key != f"Bearer {JYJ_API_KEY}": raise ValueError("无效的授权密钥")
        else:
            if self.auth_key not in (f"Bearer sk-{USERNAME}", f"Bearer {JYJ_API_KEY}"):
                raise ValueError("无效的授权密钥")

    def _requires_web_search(self, prompt: str) -> bool:
        p = prompt.strip(); return p.endswith("??") or p.endswith("？？")

    def _extract_request_params(self) -> dict:
        params = {}
        for k in ("max_tokens", "temperature", "workspace", "home"):
            if k in self.data and self.data[k]:
                params[k] = self.data[k].strip() if isinstance(self.data[k], str) else self.data[k]
        if "modalities" in self.data and isinstance(self.data["modalities"], list):
            params["modalities"] = self.data["modalities"]
        if "reasoning" in self.data and isinstance(self.data["reasoning"], dict):
            params["reasoning"] = self.data["reasoning"]
        return params

    def _after_generation(self, request_id, log_model, usage, elapsed, ttft, tps,
                          mem0_user_id, last_user_content, full_assistant, log_type="", leaf_model=""):
        if usage and usage.get("prompt_tokens") is not None:
            cb = usage.get("cost_breakdown") or {}
            comp = usage.get("completion_tokens", 0) or 0
            cpu = cb.get("input_usd", 0) + cb.get("cache_read_usd", 0)
            try:
                it = (usage.get("completion_tokens_details") or {}).get("image_tokens", 0) or 0
                lt = "image_generation" if it > 0 else ""
                write_usage_log(model_name=log_model, prompt_tokens=usage["prompt_tokens"], completion_tokens=comp,
                                ttft=ttft, elapsed_time=elapsed, tps=tps, cost_usd=cb.get("total_usd", 0),
                                cost_prompt_usd=cpu, cost_completion_usd=cb.get("completion_usd", 0),
                                request_id=request_id, cache_read_tokens=usage.get("cache_read_tokens", 0), log_type=lt,
                                leaf_model=leaf_model)
            except Exception as e: logger.warning("usage_log.write failed: %s", e)
        if mem0_user_id and last_user_content and full_assistant:
            try:
                from .memory import add_memory
                add_memory([{"role": "user", "content": last_user_content},
                            {"role": "assistant", "content": full_assistant}], user_id=mem0_user_id)
            except Exception as e: logger.warning("add_memory failed: %s", e, exc_info=True)

    def _finalize_and_log(self, request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id,
                          last_user_content, full_assistant, collected_images, tool_calls_list,
                          full_reasoning="", *, provider_name="", preset="", generation_id=None, upstream_id=""):
        leaf_model = resolve_leaf_model(log_model, upstream_id)
        self._after_generation(request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id,
                               last_user_content, full_assistant, leaf_model=leaf_model)
        im = _extract_images_metadata(collected_images)
        write_chat_log_mongo(request_id=request_id, model=log_model, request_body=self.data,
                             response_content=full_assistant, response_reasoning=full_reasoning,
                             response_usage=normalize_usage(usage), response_tool_calls=tool_calls_list,
                             response_images=im, elapsed=elapsed, ttft=ttft, status="ok",
                              provider=provider_name or None, preset=preset or None,
                              user_id=self.log_user_id, generation_id=generation_id, leaf_model=leaf_model)
        if collected_images: save_images(request_id, collected_images)

    def _generate_and_log(self, provider, config, request_model="", mem0_user_id=None,
                          last_user_content=None, stream=True, *, provider_name="", preset="",
                          msgs=None) -> Response:
        start = time.time(); rid = gen_request_id()
        try: config["_request_id"] = rid
        except Exception: pass
        if isinstance(provider, GeminiProtocol):
            sk = self.jchat_session_id or self.log_user_id
            if not sk and self.messages:
                first_user = next((m for m in self.messages if m.get("role") == "user"), None)
                if first_user:
                    _c = first_user.get("content") or ""
                    _raw = _c if isinstance(_c, str) else json.dumps(_c, sort_keys=True)
                    sk = f"msg_{hash(_raw) & 0x7FFFFFFF}"
            if sk:
                config["_thought_sig_session_key"] = str(sk)
        last_usage = None; ttft_s = None; _gid = ""
        log_m = request_model or config.get("model_name") or config.get("openrouter_model_name") or ""
        if log_m.endswith(":or"): log_m = log_m[:-3]

        def gen(ds, cfg=None, prov=None):
            nonlocal last_usage, ttft_s, _gid
            if cfg is None: cfg = config
            if prov is None: prov = provider
            cfg_cur, prov_cur = cfg, prov
            tried: set = set()
            while True:
                cc, cr, tcl, cim = [], [], [], []; _std = False; upstream_error = ""
                emitted = False; fo = False
                _uid = cfg_cur.get("_upstream_id") or ""
                try:
                    for ch in prov_cur.generate(cfg_cur):
                        if ttft_s is None: ttft_s = round(max(0.0, time.time() - start), 3)
                        if len(ch) >= 3 and ch[2]: last_usage = ch[2]
                        if len(ch) >= 2:
                            t, v = ch[1], ch[0]
                            if t == CHUNK_UPSTREAM_ERROR:
                                upstream_error = str(v)
                                cc.append(upstream_error)
                                if _uid: up_mark_failure(_uid, upstream_error)
                                if emitted:
                                    # 已向客户端输出过内容，无法安全重跑 → 透传错误/中断
                                    if ds:
                                        yield upstream_error, CHUNK_CONTENT, ch[2] if len(ch) >= 3 else None
                                    break
                                # HTTP 阶段失败（429/5xx，未输出任何内容）→ 切换下一候选上游
                                nxt = self._next_failover(config, tried) if _uid else None
                                if nxt is None:
                                    if ds:
                                        yield upstream_error, CHUNK_CONTENT, ch[2] if len(ch) >= 3 else None
                                    break
                                tried.add(_uid)
                                nxt_cfg, nxt_pn = nxt
                                logger.warning("流式/聚合 failover: %s 失败(%s) → %s",
                                               _uid, str(upstream_error)[:80], nxt_cfg.get("_upstream_id"))
                                notify_failover(log_m or request_model or "", _uid,
                                                nxt_cfg.get("_upstream_id"), str(upstream_error))
                                cfg_cur = nxt_cfg
                                prov_cur = self._create_provider(nxt_pn, msgs or self.messages, nxt_cfg)
                                _gid = ""  # 重置 generation id，新上游会有新 id
                                fo = True
                                break
                            if t == CHUNK_CONTENT and v:
                                cc.append(str(v)); emitted = True
                            elif t == CHUNK_REASONING and v:
                                cr.append(str(v)); emitted = True
                            elif t == CHUNK_TOOL_CALLS and v:
                                tcl.extend(v if isinstance(v, list) else [v]); emitted = True
                                if ds and not _std: yield ch
                            elif t == CHUNK_TOOL_CALL_DELTA and v:
                                _std = True; emitted = True
                                if ds: yield ch
                            elif t == CHUNK_IMAGES and v:
                                cim.extend(v if isinstance(v, list) else [v]); emitted = True
                            elif t == CHUNK_GENERATION_ID and v: _gid = v
                            if ds and t not in (CHUNK_TOOL_CALL_DELTA, CHUNK_TOOL_CALLS): yield ch
                except Exception as e:
                    ee = round(max(0.0, time.time() - start), 3); te = round(ttft_s, 3) if ttft_s else None
                    if _uid: up_mark_failure(_uid, str(e))
                    write_chat_log_mongo(request_id=rid, model=log_m, request_body=self.data, response_content="",
                                         response_usage=None, response_tool_calls=None, elapsed=ee, ttft=te,
                                         status="error", provider=provider_name or None, preset=preset or None,
                                         error_message=str(e), user_id=self.log_user_id)
                    raise
                if fo:
                    continue
                u, el = last_usage, round(max(0.0, time.time() - start), 3)
                tt = ttft_s or 0.0; fc = "".join(cc).strip(); fr = "".join(cr).strip()
                if upstream_error:
                    write_chat_log_mongo(request_id=rid, model=log_m, request_body=self.data, response_content=fc,
                                         response_usage=u, response_tool_calls=tcl, response_images=cim, elapsed=el,
                                         ttft=tt, status="error", provider=provider_name or None, preset=preset or None,
                                         error_message=upstream_error, user_id=self.log_user_id, generation_id=_gid or None)
                    if ds:
                        break
                    raise FailoverError(upstream_error)
                if _uid: up_mark_success(_uid)
                if ds:
                    comp = (u or {}).get("completion_tokens", 0) or 0
                    gt = el - tt; tps = round(comp / gt, 3) if gt >= 0.1 and comp else None
                    threading.Thread(target=self._finalize_and_log, args=(rid, log_m, u, el, tt, tps,
                                     mem0_user_id, last_user_content, fc, cim, tcl, fr),
                                     kwargs={"provider_name": provider_name, "preset": preset, "generation_id": _gid or None,
                                             "upstream_id": _uid},
                                     daemon=False).start()
                else:
                    return GenResult(content=fc, reasoning=fr, usage=u, elapsed=el, ttft=tt, tool_calls=tcl, images=cim, upstream_id=_uid)
                break

        if stream:
            ctx = {"cancel": threading.Event(), "resp": None}
            config["_stream_cancel_context"] = ctx
            # async 桥接：同步生成器在默认线程池持续产出，event loop 只 await queue，
            # 客户端断开时经 StreamWithClose.close → cancel event → provider 提前关流，线程快速回收。
            sync_iter = StreamWithClose(gen(True), ctx)
            r = self.response.stream_async(_sync_gen_to_async(sync_iter))
            r.headers["X-Request-Id"] = rid
            return r
        # 非流式：若配置了候选上游列表，失败时自动 failover 到下一个健康候选
        cfg_cur, pn_cur = config, provider
        tried = set()
        result = None
        last_err = ""
        while True:
            try:
                it = gen(False, cfg_cur, pn_cur)
                result = None
                while True:
                    next(it)
            except StopIteration as e:
                result = e.value
                break
            except FailoverError as e:
                last_err = str(e)
                failed_uid = cfg_cur.get("_upstream_id") or ""
                tried.add(failed_uid)
                nxt = self._next_failover(config, tried)
                if nxt is None:
                    break
                nxt_cfg, nxt_pn_name = nxt
                logger.warning("请求级 failover: %s 故障(%s)，切换到 %s", failed_uid, str(e)[:80], nxt_cfg.get("_upstream_id"))
                notify_failover(log_m or request_model or "", failed_uid, nxt_cfg.get("_upstream_id", ""), str(e))
                cfg_cur = nxt_cfg
                pn_cur = self._create_provider(nxt_pn_name, msgs or self.messages, nxt_cfg)
                continue
        if result is None:
            if last_err:
                candidates = config.get("upstreams") or []
                notify_all_down(log_m or request_model or "", candidates, last_err)
                raise FailoverError(f"所有候选上游均失败: {last_err}")
            result = GenResult()
        _u = result.usage or {}
        _comp = _u.get("completion_tokens", 0) or 0
        _gt = result.elapsed - result.ttft
        _tps = round(_comp / _gt, 3) if _gt >= 0.1 and _comp else None
        self._finalize_and_log(rid, log_m, result.usage, result.elapsed, result.ttft, _tps, mem0_user_id,
                               last_user_content, result.content, result.images, result.tool_calls,
                               result.reasoning, provider_name=provider_name, preset=preset, generation_id=_gid or None,
                               upstream_id=result.upstream_id)
        r = self.response.json_response(result.content, result.usage, result.tool_calls, rid,
                                         images=result.images, generation_id=_gid or None,
                                         reasoning=result.reasoning)
        r.headers["X-Request-Id"] = rid
        return r

    def _create_provider(self, pn, msgs, config):
        cls = _PROVIDER_CLASSES.get(pn)
        if not cls: raise ValueError(f"Invalid provider: {pn}")
        if pn == "openai-chat-completions":
            return cls(msgs, self.tools, self.tool_choice, attribution_headers=self._openrouter_attribution_headers)
        if pn == "gemini": return cls(msgs, self.tools, self.prompt)
        return cls(msgs, self.tools, self.tool_choice)

    def _affinity_key(self) -> str | None:
        """会话亲和键（PROP-020）：session_id > user_id > mem0_user_id > 弱哈希。"""
        if self.jchat_session_id:
            return f"session:{self.jchat_session_id}"
        if self.log_user_id:
            return f"user:{self.log_user_id}"
        if self.mem0_user_id:
            return f"user:{self.mem0_user_id}"
        return weak_affinity_key(self.messages)

    def _resolve_and_merge(self, cfg: dict) -> tuple:
        """按 PROP-010/020/030/060 选择活跃上游并合入 config。返回 (cfg, provider_name)。

        - 候选列表优先取亲和命中的健康上游（PROP-020）；
        - 否则按 PROP-060 动态得分（成本×时段×配额×健康）选最高分；
        - 全部不可用时取最近到期的（尽力而为）。
        """
        upstreams = cfg.get("upstreams")
        if not upstreams:
            # 无候选上游：用显式 protocol/provider，缺省回落到 DEFAULT_PROVIDER
            pn = cfg.get("protocol") or cfg.get("provider") or DEFAULT_PROVIDER
            return cfg, pn
        model = cfg.get("model_name") or ""
        ak = self._affinity_key()
        chosen, reason = choose(upstreams, model, ak)
        ch = CHANNELS[chosen]
        cfg = dict(cfg)
        cfg["_upstream_id"] = chosen
        cfg["_provider_label"] = chosen
        cfg["routing_reason"] = reason
        cfg["model_name"] = cfg.get("model_name") or chosen
        cfg["base_url"] = ch.base_url
        cfg["api_key"] = ch.api_key
        if ch.proxy is not None:
            cfg["proxy"] = ch.proxy
        if ch.extra:
            cfg["extra_body"] = ch.extra
        if ch.max_tokens and not cfg.get("max_tokens"):
            cfg["max_tokens"] = ch.max_tokens
        if ch.reasoning and not cfg.get("reasoning"):
            cfg["reasoning"] = ch.reasoning
        if ak:
            affinity_set(model, ak, chosen)
        return cfg, ch.provider

    def _next_failover(self, base_cfg: dict, tried: set) -> tuple | None:
        """failover：按 PROP-060 得分序，找下一个未尝试且健康的候选。返回 (cfg, provider_name) 或 None。

        与 _resolve_and_merge 同源：首选失败（429/5xx）后，按「成本×时段×配额」序切下一个。
        """
        upstreams = base_cfg.get("upstreams") or []
        # 按得分降序排列（同 choose 的排序），跳过已尝试与不健康
        ordered = sorted(((score(uid), uid) for uid in upstreams if uid not in tried),
                         key=lambda x: -x[0])
        for _, uid in ordered:
            if uid not in CHANNELS:
                continue
            if not up_is_healthy(uid):
                continue
            ch = CHANNELS[uid]
            cfg = dict(base_cfg)
            cfg["_upstream_id"] = uid
            cfg["model_name"] = base_cfg.get("model_name") or uid
            cfg["base_url"] = ch.base_url
            cfg["api_key"] = ch.api_key
            if ch.proxy is not None:
                cfg["proxy"] = ch.proxy
            if ch.extra:
                cfg["extra_body"] = ch.extra
            if ch.max_tokens and not cfg.get("max_tokens"):
                cfg["max_tokens"] = ch.max_tokens
            if ch.reasoning and not cfg.get("reasoning"):
                cfg["reasoning"] = ch.reasoning
            # 打破旧亲和，指向新通道
            ak = self._affinity_key()
            if ak:
                affinity_set(base_cfg.get("model_name") or "", ak, uid)
            return cfg, ch.provider
        return None

    def _route_request(self, msgs, web_search, params) -> tuple:
        req = self._req_model
        if "/" not in req: return self._route_simple(req, msgs, web_search, params)
        f, s = req.split("/", 1)
        if "jyj.cx" in f.lower(): return self._route_jyjcx(s, msgs, web_search, params)
        if f.lower() in ("rawchat", "openai-responses"):
            return self._route_rawchat(s, msgs, params)
        if f.lower() == "ds": return self._route_ds(s, msgs, params)
        if f.lower() == "ark" or f.lower().startswith("ark-"):
            return self._route_ark(s, msgs, params, prefix=f)
        if f.lower() == "oc": return self._route_oc(s, msgs, params)
        if f.lower() == "or": return self._route_or(s, msgs, params)
        cfg = {"model_name": req}; cfg.update(params)
        return OpenAIChatProtocol(msgs, self.tools, self.tool_choice), cfg, "openai-chat-completions", ""

    def _route_ds(self, mk, msgs, params) -> tuple:
        """ds/ 前缀 = DeepSeek 官方直连（Responses 协议，如 ds/flash:none）。"""
        key = f"ds/{mk}"
        ck = resolve_alias(key)
        if ck not in MODEL_CONFIGS:
            ck = key if key in MODEL_CONFIGS else None
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            return self._create_provider(pn, msgs, cfg), cfg, pn, ck
        cfg = {"model_name": mk}; cfg.update(params)
        return self._create_provider("openai-responses", msgs, cfg), cfg, "openai-responses", ""

    def _route_ark(self, mk, msgs, params, prefix="ark") -> tuple:
        """ark 系路由：ark/xxx（旧名）与 ark-<账号>/dsv4f（新名，如 ark-jiangyj/dsv4f）。

        形如 ark-jiangyj/dsv4f 时 key=f"{prefix}/{mk}"，直接命中 MODEL_CONFIGS 新条目
        （内联模型，无 upstreams）；ark/jiangyj 等旧名经 MODEL_ALIASES 解析到新名。
        """
        key = f"{prefix}/{mk}"
        a = resolve_alias(key)
        ck = a if a in MODEL_CONFIGS else (key if key in MODEL_CONFIGS else None)
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            return self._create_provider(pn, msgs, cfg), cfg, pn, ck
        cfg = {"model_name": mk, "base_url": ARK_CODING_BASE_URL, "api_key": ARK_JIANGYJ_API_KEY, "proxy": ""}
        cfg.update(params)
        return self._create_provider("openai-chat-completions", msgs, cfg), cfg, "openai-chat-completions", ""

    def _route_oc(self, mk, msgs, params) -> tuple:
        """oc/ 前缀 = OpenCode Go 订阅上游（如 oc/flash → deepseek-v4-flash 走订阅额度）。"""
        key = f"oc/{mk}"
        a = resolve_alias(key)
        ck = a if a in MODEL_CONFIGS else (key if key in MODEL_CONFIGS else None)
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            return self._create_provider(pn, msgs, cfg), cfg, pn, ck
        cfg = {"model_name": mk, "base_url": OPENCODE_BASE_URL, "api_key": OPENCODE_API_KEY, "proxy": ""}
        cfg.update(params)
        return self._create_provider("openai-chat-completions", msgs, cfg), cfg, "openai-chat-completions", ""

    def _route_or(self, mk, msgs, params) -> tuple:
        """or/ 前缀 = OpenRouter 通道（如 or/dsv4f → deepseek/deepseek-v4-flash-0731 走储值额度）。"""
        key = f"or/{mk}"
        a = resolve_alias(key)
        ck = a if a in MODEL_CONFIGS else (key if key in MODEL_CONFIGS else None)
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            return self._create_provider(pn, msgs, cfg), cfg, pn, ck
        cfg = {"model_name": mk}
        cfg.update(params)
        return self._create_provider("openai-chat-completions", msgs, cfg), cfg, "openai-chat-completions", ""

    def _route_rawchat(self, mk, msgs, params) -> tuple:
        a = resolve_alias(mk)
        ck = a if a in MODEL_CONFIGS else (mk if mk in MODEL_CONFIGS else None)
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            return self._create_provider(pn, msgs, cfg), cfg, pn, ck
        cfg = {"model_name": mk}; cfg.update(params)
        return self._create_provider("openai-responses", msgs, cfg), cfg, "openai-responses", ""

    def _route_simple(self, raw, msgs, ws, params) -> tuple:
        a = resolve_alias(raw)
        ck = a if a in MODEL_CONFIGS else (raw if raw in MODEL_CONFIGS else None)
        if ck:
            cfg = MODEL_CONFIGS[ck].copy(); cfg.update(params)
            cfg, pn = self._resolve_and_merge(cfg)
            preset = ck
            return self._create_provider(pn, msgs, cfg), cfg, pn, preset
        if "gemini" in raw.lower():
            cfg = {"model_name": raw}; cfg.update(params)
            return GeminiProtocol(msgs, self.tools, self.prompt), cfg, "gemini", ""
        cfg = {"model_name": raw}; cfg.update(params)
        return self._create_provider("openai-chat-completions", msgs, cfg), cfg, "openai-chat-completions", ""

    def _route_jyjcx(self, mk, msgs, ws, params) -> tuple:
        mk = resolve_alias(mk) or mk
        if mk not in MODEL_CONFIGS: mk = "flash"
        cfg = MODEL_CONFIGS[mk].copy(); cfg.update(params)
        cfg, pn = self._resolve_and_merge(cfg)
        if ws and pn != "ark": return GeminiProtocol(msgs, self.tools, self.prompt), cfg, pn, mk
        if ws and pn == "ark": cfg["use_web_search"] = True
        return self._create_provider(pn, msgs, cfg), cfg, pn, mk

    def process(self) -> Response:
        req = self._req_model; ws = self._requires_web_search(self.prompt)
        params = self._extract_request_params(); msgs = self.messages
        try:
            if self.mem0_user_id:
                from .memory import build_messages_with_memory
                msgs = build_messages_with_memory(self.messages, self.mem0_user_id, self.prompt)
            luc = extract_prompt_from_messages(self.messages)
            p, c, pn, preset = self._route_request(msgs, ws, params)
            return self._generate_and_log(p, c, request_model=req, mem0_user_id=self.mem0_user_id,
                                          last_user_content=luc, stream=self.stream,
                                          provider_name=pn, preset=preset, msgs=msgs)
        except Exception as e:
            rid = gen_request_id()
            write_chat_log_mongo(request_id=rid, model=req, request_body=self.data, response_content="",
                                 response_usage=None, response_tool_calls=None, elapsed=0.0, ttft=None,
                                 status="error", error_message=str(e), user_id=self.log_user_id)
            raise
