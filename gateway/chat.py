import asyncio, base64, io, json, logging, sys, threading, time
from typing import Any, Dict, Tuple, NamedTuple
from starlette.responses import Response
from PIL import Image

from .settings import MODEL_ALIASES, resolve_leaf_model, CHAT_COMPLETIONS_DEBUG
from .response import ChatResponse, normalize_usage
from .messages import extract_prompt_from_messages, sanitize_tool_messages, messages_include_image
from .logging.usage import write_async as write_usage_log, gen_request_id
from .logging.completions import write_async as write_chat_log_mongo
from .storage.images import save_async as save_images
from .providers import GeminiProtocol
from .events import Event, EventKind
from .affinity import weak_affinity_key
from .upstream_health import mark_failure as up_mark_failure
from .upstream_health import mark_success as up_mark_success
from .failover import notify_failover, notify_all_down
from .secrets import USERNAME, JYJ_API_KEY
from .router import ModelRouter, resolve_and_merge as _resolve_merge
from .providers.registry import create_provider
from .request_executor import RequestExecutor
from .observability import RequestContext, record_metric


class FailoverError(RuntimeError):
    """非流式请求上游失败，需 failover 到下一个候选。"""


logger = logging.getLogger(__name__)


class GenResult(NamedTuple):
    content: str = ""
    reasoning: str = ""
    usage: dict | None = None
    elapsed: float = 0.0
    ttft: float = 0.0
    tool_calls: list = []
    images: list = []
    leaf_model: str = ""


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
        # 归一化不完整 tool_calls/tool 序列（补齐缺失结果、降级孤立结果），
        # 避免请求本身非法导致所有叶子 400 并连环 failover。self.data 保留原始请求供日志。
        self.messages = sanitize_tool_messages(self.data.get("messages", []))
        # 请求含图时只允许路由到支持图像输入的叶子（见 filter_candidates_by_input）
        self.require_input = "image" if messages_include_image(self.messages) else None
        self.tools = self.data.get("tools", []); self.tool_choice = self.data.get("tool_choice", "auto")
        self.prompt = extract_prompt_from_messages(self.messages)
        uid = str(self.data.get("user_id") or self.data.get("mem0_user_id") or "").strip() or None
        self.log_user_id = uid; self.session_type = self.data.get("session_type")
        self.use_memory = self.data.get("use_memory") is True
        self.mem0_user_id = uid if (self.use_memory and uid) else None
        # 下游协议默认返回完整 JSON；需要 SSE 的客户端必须显式传 stream=true。
        # provider 层不受此开关影响：上游仍统一采用流式传输，由这里负责聚合或透传。
        self.stream = self.data.get("stream", False)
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
                                leaf_model=leaf_model, status="ok")
            except Exception as e: logger.warning("usage_log.write failed: %s", e)
        if mem0_user_id and last_user_content and full_assistant:
            try:
                from .memory import add_memory
                add_memory([{"role": "user", "content": last_user_content},
                            {"role": "assistant", "content": full_assistant}], user_id=mem0_user_id)
            except Exception as e: logger.warning("add_memory failed: %s", e, exc_info=True)

    def _finalize_and_log(self, request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id,
                          last_user_content, full_assistant, collected_images, tool_calls_list,
                          full_reasoning="", *, provider_name="", preset="", generation_id=None, leaf_model=""):
        leaf_model = resolve_leaf_model(log_model, leaf_model)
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

    async def _generate_and_log(self, provider, config, request_model="", mem0_user_id=None,
                                last_user_content=None, stream=False, *, provider_name="", preset="",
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

        def _safe_leaf(cur_cfg, model_key):
            """兜底取叶子模型名：cur_cfg 可能尚未绑定（上游预检失败即断开）。"""
            try:
                return (cur_cfg or {}).get("_leaf_model") or resolve_leaf_model(model_key)
            except Exception:
                return resolve_leaf_model(model_key)

        async def gen(ds, cfg=None, prov=None, result_box=None, executor=None):
            nonlocal last_usage, ttft_s, _gid
            _logged = {"done": False}
            if cfg is None: cfg = config
            if prov is None: prov = provider
            if executor is None:
                # 流式：gen 内自建 RequestExecutor，首次候选即当前 cfg/prov（不重建）
                executor = RequestExecutor(prov, cfg, config, self._create_provider, self._affinity_key,
                                           require_input=self.require_input)
                cand = executor.next()
                if cand is None:
                    raise FailoverError("无可用候选上游")
                prov_cur, cfg_cur, _pn0 = cand
            else:
                # 非流式：共享外层 executor（首次已消费），当前候选已传入
                prov_cur, cfg_cur = prov, cfg
            try:
                while True:
                    cc, cr, tcl, cim = [], [], [], []; _std = False; upstream_error = ""
                    emitted = False; fo = False
                    _leaf = cfg_cur.get("_leaf_model") or resolve_leaf_model(log_m or request_model)
                    _channel = cfg_cur.get("channel") or ""
                    try:
                        # P2 消费端直消费事件流（PROP-083）：协议统一产出 Event
                        async for ev in prov_cur.generate(cfg_cur):
                            if ttft_s is None: ttft_s = round(max(0.0, time.time() - start), 3)
                            if ev.usage: last_usage = ev.usage
                            k = ev.kind
                            if k is EventKind.UPSTREAM_ERROR:
                                upstream_error = str(ev.payload)
                                cc.append(upstream_error)
                                if _channel: up_mark_failure(_channel, upstream_error)
                                if emitted or ev.meta.get("phase") == "after_emit":
                                    # 已向客户端输出过内容，无法安全重跑 → 透传错误/中断
                                    if ds:
                                        yield Event(EventKind.TEXT_DELTA, upstream_error, ev.usage)
                                    break
                                # HTTP 阶段失败（429/5xx，未输出任何内容）→ 切换下一候选上游（P4 executor 收口）
                                nxt = executor.next() if _leaf else None
                                if nxt is None:
                                    if ds:
                                        yield Event(EventKind.TEXT_DELTA, upstream_error, ev.usage)
                                    break
                                nxt_prov, nxt_cfg, _nxt_pn = nxt
                                logger.warning("流式/聚合 failover: %s 失败(%s) → %s",
                                               _leaf, str(upstream_error)[:500], nxt_cfg.get("_leaf_model"))
                                notify_failover(log_m or request_model or "", _leaf,
                                               nxt_cfg.get("_leaf_model"), str(upstream_error))
                                cfg_cur = nxt_cfg
                                prov_cur = nxt_prov
                                _gid = ""  # 重置 generation id，新上游会有新 id
                                fo = True
                                break
                            if k is EventKind.TEXT_DELTA:
                                # 累积看 payload 非空；透传无条件（空 content 哨兵帧带 final usage，需传给 response）
                                if ev.payload:
                                    cc.append(str(ev.payload)); emitted = True
                                if ds: yield ev
                            elif k is EventKind.REASONING_DELTA:
                                if ev.payload:
                                    cr.append(str(ev.payload)); emitted = True
                                if ds: yield ev
                            elif k is EventKind.TOOL_CALL_END and ev.payload:
                                tcl.append(ev.payload); emitted = True
                                if ds and not _std: yield ev
                            elif k is EventKind.TOOL_CALL_START and ev.payload:
                                # tool_call 首帧（带 name）须透传，供 response 组装出符合
                                # OpenAI 流式协议的首帧（KiloCode/AI SDK 强校验 function.name）
                                emitted = True
                                if ds: yield ev
                            elif k is EventKind.TOOL_CALL_DELTA and ev.payload:
                                _std = True; emitted = True
                                if ds: yield ev
                            elif k is EventKind.IMAGE_PART and ev.payload:
                                if isinstance(ev.payload, list): cim.extend(ev.payload)
                                else: cim.append(ev.payload)
                                emitted = True
                                if ds: yield ev
                            elif k is EventKind.GENERATION_ID and ev.payload:
                                _gid = ev.payload
                    except Exception as e:
                        ee = round(max(0.0, time.time() - start), 3); te = round(ttft_s, 3) if ttft_s else None
                        if _channel: up_mark_failure(_channel, str(e))
                        record_metric(RequestContext(request_id=rid, model=log_m,
                                                     leaf_model=resolve_leaf_model(log_m, _leaf), channel=_channel,
                                                     protocol=provider_name or "", elapsed=ee, ttft=te,
                                                     status="error", error=str(e)))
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
                        record_metric(RequestContext(request_id=rid, model=log_m,
                                                     leaf_model=resolve_leaf_model(log_m, _leaf), channel=_channel,
                                                     protocol=provider_name or "", elapsed=el, ttft=tt, usage=u or {},
                                                     status="error", error=upstream_error, generation_id=_gid or None))
                        write_chat_log_mongo(request_id=rid, model=log_m, request_body=self.data, response_content=fc,
                                             response_usage=u, response_tool_calls=tcl, response_images=cim, elapsed=el,
                                             ttft=tt, status="error", provider=provider_name or None, preset=preset or None,
                                             error_message=upstream_error, user_id=self.log_user_id, generation_id=_gid or None)
                        if ds:
                            break
                        raise FailoverError(upstream_error)
                    if _channel: up_mark_success(_channel)
                    record_metric(RequestContext(request_id=rid, model=log_m,
                                                 leaf_model=resolve_leaf_model(log_m, _leaf), channel=_channel,
                                                 protocol=provider_name or "", elapsed=el, ttft=tt, usage=u or {},
                                                 status="ok", generation_id=_gid or None))
                    if ds:
                        comp = (u or {}).get("completion_tokens", 0) or 0
                        gt = el - tt; tps = round(comp / gt, 3) if gt >= 0.1 and comp else None
                        _logged["done"] = True
                        threading.Thread(target=self._finalize_and_log, args=(rid, log_m, u, el, tt, tps,
                                         mem0_user_id, last_user_content, fc, cim, tcl, fr),
                                         kwargs={"provider_name": provider_name, "preset": preset, "generation_id": _gid or None,
                                                 "leaf_model": _leaf},
                                         daemon=False).start()
                    else:
                        result_box["result"] = GenResult(content=fc, reasoning=fr, usage=u, elapsed=el, ttft=tt, tool_calls=tcl, images=cim, leaf_model=_leaf)
                    break

            finally:
                # 客户端提前断开（Codex/Kilo 拿到结果即断连）时 CancelledError 继承 BaseException，
                # 上面的 except Exception 捕不到，成功落库点在 break 之后同样被跳过 —— 曾致
                # MySQL llm_usage_logs 缺失约 50% 请求（2026-09-14 实测）。此处兜底落库：
                # 仅在正常路径未落库（_logged["done"] 为假）且已拿到 usage 时补写，避免重复计数。
                if ds and not _logged["done"] and last_usage:
                    if ttft_s is None: ttft_s = round(max(0.0, time.time() - start), 3)
                    el = round(max(0.0, time.time() - start), 3)
                    tt = ttft_s or 0.0
                    comp = (last_usage or {}).get("completion_tokens", 0) or 0
                    gt = el - tt; tps = round(comp / gt, 3) if gt >= 0.1 and comp else None
                    _logged["done"] = True
                    try:
                        self._finalize_and_log(
                            rid, log_m, last_usage, el, tt, tps, mem0_user_id,
                            last_user_content, "", [], [], "",
                            provider_name=provider_name, preset=preset,
                            generation_id=_gid or None,
                            leaf_model=_safe_leaf(cfg_cur, log_m))
                    except Exception as _e:
                        logger.warning("disconnect fallback logging failed: %s", _e)

        if stream:
            # 原生异步流式：provider async 生成器直接喂 StreamingResponse（stream_async），
            # 无线程池/queue 桥接。客户端断开时 Starlette 取消 generate() task → async for
            # 传播 CancelledError → provider async 生成器 aclose → AsyncClient 关流，干净回收。
            r = self.response.stream_async(gen(True))
            r.headers["X-Request-Id"] = rid
            return r
        # 非流式：failover 由 RequestExecutor 统一管理（P4），gen 内试全部候选
        executor = RequestExecutor(provider, config, config, self._create_provider, self._affinity_key,
                                   require_input=self.require_input)
        executor.next()  # 消费首次（= 当前 config/provider，已尝试）
        cfg_cur, pn_cur = config, provider
        result = None
        last_err = ""
        while True:
            result_box: dict = {}
            try:
                async for _ in gen(False, cfg_cur, pn_cur, result_box, executor=executor):
                    pass
                result = result_box.get("result")
                break
            except FailoverError as e:
                last_err = str(e)
                break  # gen 内已尝试所有候选（executor 耗尽）
        if result is None:
            if last_err:
                candidates = config.get("candidates") or []
                notify_all_down(log_m or request_model or "", candidates, last_err)
                raise FailoverError(f"所有候选上游均失败: {last_err}")
            result = GenResult()
        _u = result.usage or {}
        _comp = _u.get("completion_tokens", 0) or 0
        _gt = result.elapsed - result.ttft
        _tps = round(_comp / _gt, 3) if _gt >= 0.1 and _comp else None
        # _finalize_and_log 内含同步 mem0/mongo 写入 → 丢线程池，避免阻塞 event loop
        await asyncio.to_thread(self._finalize_and_log, rid, log_m, result.usage, result.elapsed, result.ttft, _tps,
                                mem0_user_id, last_user_content, result.content, result.images, result.tool_calls,
                                result.reasoning, provider_name=provider_name, preset=preset,
                                generation_id=_gid or None, leaf_model=result.leaf_model)
        r = self.response.json_response(result.content, result.usage, result.tool_calls, rid,
                                         images=result.images, generation_id=_gid or None,
                                         reasoning=result.reasoning)
        r.headers["X-Request-Id"] = rid
        return r

    def _create_provider(self, pn, cfg):
        """构造 provider（经 registry.create_provider + ProtocolContext，P2c 统一）。"""
        from .providers.context import ProtocolContext
        return create_provider(pn, ProtocolContext(
            messages=self.messages, tools=self.tools, tool_choice=self.tool_choice,
            prompt=self.prompt, attribution_headers=self._openrouter_attribution_headers,
            session=self.jchat_session_id,
        ))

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
        """按 PROP-010/020/030/060 选活跃上游并合入 config（委托 ModelRouter 共用实现）。"""
        return _resolve_merge(cfg, self._affinity_key)

    def _route_request(self, msgs, web_search, params) -> tuple:
        """声明式路由（PROP-083 P1）：模型名 → (provider, cfg, provider_name, preset)。

        由 ModelRouter 规则表驱动（见 gateway/router.py），取代原 9 个 _route_* 方法；
        新增上游 = 加 RouteRule + MODEL_CONFIGS 条目，不写路由方法。
        """
        router = ModelRouter(
            self._req_model, msgs, self.tools, self.tool_choice,
            prompt=self.prompt, params=params, web_search=web_search,
            attribution_headers=self._openrouter_attribution_headers,
            affinity_key=self._affinity_key,
            session=self.jchat_session_id,
            require_input=self.require_input,
        )
        provider, cfg, pn, preset, _rule = router.route()
        return provider, cfg, pn, preset

    async def process(self) -> Response:
        req = self._req_model; ws = self._requires_web_search(self.prompt)
        params = self._extract_request_params(); msgs = self.messages
        try:
            if self.mem0_user_id:
                from .memory import build_messages_with_memory
                msgs = await asyncio.to_thread(build_messages_with_memory, self.messages, self.mem0_user_id, self.prompt)
            luc = extract_prompt_from_messages(self.messages)
            p, c, pn, preset = await asyncio.to_thread(self._route_request, msgs, ws, params)
            return await self._generate_and_log(p, c, request_model=req, mem0_user_id=self.mem0_user_id,
                                                last_user_content=luc, stream=self.stream,
                                                provider_name=pn, preset=preset, msgs=msgs)
        except Exception as e:
            rid = gen_request_id()
            write_chat_log_mongo(request_id=rid, model=req, request_body=self.data, response_content="",
                                 response_usage=None, response_tool_calls=None, elapsed=0.0, ttft=None,
                                 status="error", error_message=str(e), user_id=self.log_user_id)
            raise
