import asyncio, base64, hashlib, io, json, logging, sys, threading, time
from typing import Any, Dict, Tuple, NamedTuple
from starlette.responses import Response
from PIL import Image

from .settings import MODEL_ALIASES, resolve_leaf_model, CHAT_COMPLETIONS_DEBUG
from .response import ChatResponse, normalize_usage
from .messages import extract_prompt_from_messages, sanitize_tool_messages, messages_include_image
from .image_budget import has_base64_images, shrink_images_in_messages
from .logging.usage import write_async as write_usage_log, gen_request_id
from .logging.completions import write_async as write_chat_log_mongo
from .storage.images import save_async as save_images
from .providers import GeminiProtocol
from .events import Event, EventKind
from .failover import notify_all_down
from .secrets import validate_api_auth
from .router import ModelRouter, resolve_and_merge as _resolve_merge
from .providers.registry import create_provider
from .request_executor import RequestExecutor
from .observability import RequestContext, RequestLifecycle, record_metric


class FailoverError(RuntimeError):
    """非流式请求上游失败，需 failover 到下一个候选。"""

    def __init__(self, message: str, leaf_model: str = "", request_id: str = ""):
        super().__init__(message)
        self.leaf_model = leaf_model
        # 供 HTTP 层把 request_id 回给客户端，便于反查主日志。
        self.request_id = request_id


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


def _lifecycle_log_kwargs(lifecycle) -> dict:
    """把请求生命周期事实转成主日志的可选字段；无 lifecycle 时保持旧行为。"""
    if lifecycle is None:
        return {}
    ctx = lifecycle.ctx
    return {
        "attempts": lifecycle.snapshot_attempts(),
        "failover_count": ctx.failover_count,
        "termination": ctx.termination,
        "transport": ctx.transport,
        "client_surface": ctx.client_surface,
    }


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
        _body = request.body
        self.data = json.loads(_body)
        self._raw_body_bytes = len(_body)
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
        self._raw_body_bytes = len(request.body)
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
    def from_body(cls, data: dict, auth_header: str = "", body_bytes: int = 0):
        inst = cls.__new__(cls)
        inst.data = data; inst.auth_key = auth_header or ""
        # 原始 HTTP body 字节数（用于图片体积治理的精确触发判断）；转换入口可为 0，回退估算。
        inst._raw_body_bytes = body_bytes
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
        # 鉴权规则与 images 面共用（secrets.validate_api_auth），避免两处口径漂移。
        validate_api_auth(self.auth_key, self._req_model)

    def _requires_web_search(self, prompt: str) -> bool:
        p = prompt.strip(); return p.endswith("??") or p.endswith("？？")

    def _extract_request_params(self) -> dict:
        params = {}
        for k in ("max_tokens", "temperature", "workspace", "home"):
            if k in self.data and self.data[k]:
                params[k] = self.data[k].strip() if isinstance(self.data[k], str) else self.data[k]
        # OpenAI-compatible clients may use the newer Chat Completions field.
        # Normalize it before model routing so the caller's limit is not replaced
        # by the route default (for example, main → dsf's 384k ceiling).
        if self.data.get("max_completion_tokens") is not None:
            params["max_tokens"] = self.data["max_completion_tokens"]
        if "modalities" in self.data and isinstance(self.data["modalities"], list):
            params["modalities"] = self.data["modalities"]
        if "reasoning" in self.data and isinstance(self.data["reasoning"], dict):
            params["reasoning"] = self.data["reasoning"]
        return params

    def _after_generation(self, request_id, log_model, usage, elapsed, ttft, tps,
                          mem0_user_id, last_user_content, full_assistant, log_type="", leaf_model="",
                          route_reason=""):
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
                                leaf_model=leaf_model, status="ok",
                                upstream_provider=usage.get("upstream_provider", ""),
                                route_reason=route_reason)
            except Exception as e: logger.warning("usage_log.write failed: %s", e)
        if mem0_user_id and last_user_content and full_assistant:
            try:
                from .memory import add_memory
                add_memory([{"role": "user", "content": last_user_content},
                            {"role": "assistant", "content": full_assistant}], user_id=mem0_user_id)
            except Exception as e: logger.warning("add_memory failed: %s", e, exc_info=True)

    def _finalize_and_log(self, request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id,
                          last_user_content, full_assistant, collected_images, tool_calls_list,
                          full_reasoning="", *, provider_name="", preset="", generation_id=None,
                          leaf_model="", lifecycle=None):
        leaf_model = resolve_leaf_model(log_model, leaf_model)
        self._after_generation(request_id, log_model, usage, elapsed, ttft, tps, mem0_user_id,
                               last_user_content, full_assistant, leaf_model=leaf_model,
                               route_reason=(lifecycle.ctx.route_reason if lifecycle else ""))
        im = _extract_images_metadata(collected_images)
        write_chat_log_mongo(request_id=request_id, model=log_model, request_body=self.data,
                             response_content=full_assistant, response_reasoning=full_reasoning,
                             response_usage=normalize_usage(usage), response_tool_calls=tool_calls_list,
                             response_images=im, elapsed=elapsed, ttft=ttft, status="ok",
                              provider=provider_name or None, preset=preset or None,
                              user_id=self.log_user_id, generation_id=generation_id, leaf_model=leaf_model,
                             requested_protocol=(lifecycle.ctx.requested_protocol if lifecycle else ""),
                             leaf_protocol=(lifecycle.ctx.leaf_protocol if lifecycle else provider_name),
                             conversion_mode=(lifecycle.ctx.conversion_mode if lifecycle else "native"),
                             conversion_loss=(lifecycle.ctx.conversion_loss if lifecycle else []),
                             upstream_provider=((usage or {}).get("upstream_provider") or ""),
                             route_reason=(lifecycle.ctx.route_reason if lifecycle else ""),
                             **_lifecycle_log_kwargs(lifecycle))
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
                    # 用稳定 hash（不用内置 hash：多 worker 进程间随机种子不同）
                    sk = "msg_" + hashlib.sha1(_raw.encode("utf-8")).hexdigest()[:16]
            if sk:
                config["_thought_sig_session_key"] = str(sk)
        last_usage = None; ttft_s = None; _gid = ""
        log_m = request_model or config.get("model_name") or config.get("openrouter_model_name") or ""
        if log_m.endswith(":or"): log_m = log_m[:-3]
        lifecycle = RequestLifecycle(RequestContext(
            request_id=rid,
            model=log_m,
            route_model=request_model or log_m,
            route_reason=(config.get("routing_reason") or ""),
            session_id=self.jchat_session_id or "",
            user_id=self.log_user_id or "",
            protocol=provider_name or "",
            requested_protocol=getattr(self, "_requested_protocol", "openai-chat-completions"),
            conversion_mode=getattr(self, "_conversion_mode", "native"),
            conversion_loss=list(getattr(self, "_conversion_loss", [])),
            client_surface=getattr(self, "_client_surface", "chat"),
            transport="sse" if stream else "http",
        ))

        def _safe_leaf(cur_cfg, model_key):
            """兜底取叶子模型名：cur_cfg 可能尚未绑定（上游预检失败即断开）。"""
            try:
                return (cur_cfg or {}).get("_leaf_model") or resolve_leaf_model(model_key)
            except Exception:
                return resolve_leaf_model(model_key)

        def _error_leaf(cur_cfg, model_key, lifecycle):
            """失败日志用：优先记实际尝试过的叶子，未开始尝试时退回解析名。"""
            ctx = getattr(lifecycle, "ctx", None)
            return getattr(ctx, "leaf_model", "") or _safe_leaf(cur_cfg, model_key)

        async def gen(ds, cfg=None, prov=None, result_box=None, executor=None):
            nonlocal last_usage, ttft_s, _gid
            _logged = {"done": False}
            cfg_cur = cfg or config
            prov_cur = prov or provider
            if executor is None:
                executor = RequestExecutor(
                    prov_cur, cfg_cur, config, self._create_provider, None,
                    require_input=self.require_input,
                    lifecycle=lifecycle,
                )

            async def provider_events(current_provider, current_config):
                async for event in current_provider.generate(current_config):
                    yield event

            async def on_failover(_from_config, _to_config, _reason):
                nonlocal _gid
                _gid = ""

            cc, cr, tcl, cim = [], [], [], []
            # 按 tool call index 记录「是否已下发过 delta」：并行调用时可能只有部分
            # 调用有 delta（上游也可能完全不发 delta、只在 END 里给完整参数），
            # 用整条流的单一布尔会导致缺 delta 的调用被抑制、参数丢失。
            _std_idx: set = set()
            upstream_error = ""
            _leaf = cfg_cur.get("_leaf_model") or resolve_leaf_model(log_m or request_model)
            _channel = cfg_cur.get("channel") or ""
            chunks_count = 0
            t_first_chunk = None
            t_last_chunk = None
            try:
                # RequestExecutor 统一负责候选、错误分类、健康和 failover；这里仅消费事件。
                async for ev in executor.execute(
                    provider_events,
                    model=log_m or request_model or "",
                    on_failover=on_failover,
                ):
                    cfg_cur = executor.current_config or cfg_cur
                    prov_cur = executor.current_provider or prov_cur
                    _leaf = cfg_cur.get("_leaf_model") or resolve_leaf_model(log_m or request_model)
                    _channel = cfg_cur.get("channel") or ""
                    now_ev = time.time()
                    k = ev.kind
                    if k in (EventKind.TEXT_DELTA, EventKind.REASONING_DELTA, EventKind.TOOL_CALL_DELTA):
                        chunks_count += 1
                        if t_first_chunk is None:
                            t_first_chunk = now_ev
                        t_last_chunk = now_ev
                    if ttft_s is None and ev.kind is not EventKind.UPSTREAM_ERROR:
                        ttft_s = round(max(0.0, now_ev - start), 3)
                    if ev.usage:
                        last_usage = ev.usage
                    if k is EventKind.UPSTREAM_ERROR:
                        upstream_error = str(ev.payload)
                        cc.append(upstream_error)
                        if ds:
                            # 流式客户端通常只显示 delta 文本；把 ID 一并放进最后一条错误文本。
                            yield Event(
                                EventKind.TEXT_DELTA,
                                f"{upstream_error} [request_id={rid}]",
                                ev.usage,
                            )
                        break
                    if k is EventKind.TEXT_DELTA:
                        if ev.payload:
                            cc.append(str(ev.payload))
                        if ds:
                            yield ev
                    elif k is EventKind.REASONING_DELTA:
                        if ev.payload:
                            cr.append(str(ev.payload))
                        if ds:
                            yield ev
                    elif k is EventKind.TOOL_CALL_END and ev.payload:
                        tcl.append(ev.payload)
                        if ds and (ev.payload.get("index") not in _std_idx):
                            yield ev
                    elif k is EventKind.TOOL_CALL_START and ev.payload:
                        if ds:
                            yield ev
                    elif k is EventKind.TOOL_CALL_DELTA and ev.payload:
                        _std_idx.add(ev.payload.get("index"))
                        if ds:
                            yield ev
                    elif k is EventKind.IMAGE_PART and ev.payload:
                        if isinstance(ev.payload, list):
                            cim.extend(ev.payload)
                        else:
                            cim.append(ev.payload)
                        if ds:
                            yield ev
                    elif k is EventKind.GENERATION_ID and ev.payload:
                        _gid = ev.payload

                u, el = last_usage, round(max(0.0, time.time() - start), 3)
                tt = ttft_s or 0.0
                fc = "".join(cc).strip()
                fr = "".join(cr).strip()
                if upstream_error:
                    ctx = lifecycle.finish(
                        status="error", error=upstream_error, termination="error",
                        usage=u or {}, elapsed=el, ttft=tt, generation_id=_gid or "",
                    )
                    record_metric(ctx)
                    write_chat_log_mongo(
                        request_id=rid, model=log_m, request_body=self.data, response_content=fc,
                        response_usage=u, response_tool_calls=tcl, response_images=cim, elapsed=el,
                        ttft=tt, status="error", provider=provider_name or None, preset=preset or None,
                        error_message=upstream_error, user_id=self.log_user_id,
                        generation_id=_gid or None,
                        leaf_model=_error_leaf(cfg_cur, log_m, lifecycle),
                        requested_protocol=ctx.requested_protocol, leaf_protocol=ctx.leaf_protocol,
                        conversion_mode=ctx.conversion_mode, conversion_loss=ctx.conversion_loss,
                        upstream_provider=((u or {}).get("upstream_provider") or ""),
                        route_reason=(ctx.route_reason or ""),
                        **_lifecycle_log_kwargs(lifecycle),
                    )
                    if not ds:
                        raise FailoverError(
                            upstream_error,
                            _error_leaf(cfg_cur, log_m, lifecycle),
                            request_id=rid,
                        )
                else:
                    ctx = lifecycle.finish(
                        status="ok", termination="completed", usage=u or {}, elapsed=el,
                        ttft=tt, generation_id=_gid or "",
                    )
                    record_metric(ctx)
                    if ds:
                        comp = (u or {}).get("completion_tokens", 0) or 0
                        tps = None
                        if comp > 0 and ttft_s is not None:
                            if chunks_count > 0:
                                stream_dur = (t_last_chunk - t_first_chunk) if (t_first_chunk is not None and t_last_chunk is not None) else 0.0
                                if chunks_count > 2 and stream_dur >= 0.05:
                                    calc_tps = round(comp / stream_dur, 3)
                                    if calc_tps <= 1500:
                                        tps = calc_tps
                            else:
                                gt = el - tt
                                if gt >= 0.1:
                                    calc_tps = round(comp / gt, 3)
                                    if calc_tps <= 1500:
                                        tps = calc_tps
                        _logged["done"] = True
                        threading.Thread(
                            target=self._finalize_and_log,
                            args=(rid, log_m, u, el, tt, tps, mem0_user_id, last_user_content,
                                  fc, cim, tcl, fr),
                            kwargs={"provider_name": provider_name, "preset": preset,
                                    "generation_id": _gid or None, "leaf_model": _leaf,
                                    "lifecycle": lifecycle},
                            daemon=False,
                        ).start()
                    else:
                        result_box["result"] = GenResult(
                            content=fc, reasoning=fr, usage=u, elapsed=el, ttft=tt,
                            tool_calls=tcl, images=cim, leaf_model=_leaf,
                        )
            except Exception as e:
                ee = round(max(0.0, time.time() - start), 3)
                te = round(ttft_s, 3) if ttft_s else None
                ctx = lifecycle.finish(
                    status="error", error=str(e), termination="error", elapsed=ee, ttft=te,
                )
                record_metric(ctx)
                write_chat_log_mongo(
                    request_id=rid, model=log_m, request_body=self.data, response_content="",
                    response_usage=None, response_tool_calls=None, elapsed=ee, ttft=te,
                    status="error", provider=provider_name or None, preset=preset or None,
                    error_message=str(e), user_id=self.log_user_id,
                    leaf_model=_error_leaf(cfg_cur, log_m, lifecycle),
                    requested_protocol=ctx.requested_protocol, leaf_protocol=ctx.leaf_protocol,
                    conversion_mode=ctx.conversion_mode, conversion_loss=ctx.conversion_loss,
                    **_lifecycle_log_kwargs(lifecycle),
                )
                raise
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
                            leaf_model=_safe_leaf(cfg_cur, log_m), lifecycle=lifecycle)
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
        executor = RequestExecutor(provider, config, config, self._create_provider, None,
                                   require_input=self.require_input, lifecycle=lifecycle)
        result = None
        last_err = ""
        last_leaf = ""
        result_box: dict = {}
        try:
            async for _ in gen(False, config, provider, result_box, executor=executor):
                pass
            result = result_box.get("result")
        except FailoverError as e:
            last_err = str(e)
            last_leaf = getattr(e, "leaf_model", "")
        if result is None:
            if last_err:
                candidates = config.get("candidates") or []
                notify_all_down(log_m or request_model or "", candidates, last_err)
                raise FailoverError(
                    f"所有候选上游均失败: {last_err}", last_leaf, request_id=rid
                )
            result = GenResult()
        _u = result.usage or {}
        _comp = _u.get("completion_tokens", 0) or 0
        _gt = result.elapsed - result.ttft
        _tps = round(_comp / _gt, 3) if _gt >= 0.1 and _comp else None
        # _finalize_and_log 内含同步 mem0/mongo 写入 → 丢线程池，避免阻塞 event loop
        await asyncio.to_thread(self._finalize_and_log, rid, log_m, result.usage, result.elapsed, result.ttft, _tps,
                                mem0_user_id, last_user_content, result.content, result.images, result.tool_calls,
                                result.reasoning, provider_name=provider_name, preset=preset,
                                generation_id=_gid or None, leaf_model=result.leaf_model,
                                lifecycle=lifecycle)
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

    def _resolve_and_merge(self, cfg: dict) -> tuple:
        """兼容入口：交给 resolver（PROP-090；不再使用会话亲和）。"""
        return _resolve_merge(cfg)

    def _route_request(self, msgs, web_search, params) -> tuple:
        """声明式路由（PROP-083 P1）：模型名 → (provider, cfg, provider_name, preset)。

        由 ModelRouter 规则表驱动（见 gateway/router.py），取代原 9 个 _route_* 方法；
        新增上游 = 加 RouteRule + MODEL_CONFIGS 条目，不写路由方法。
        """
        router = ModelRouter(
            self._req_model, msgs, self.tools, self.tool_choice,
            prompt=self.prompt, params=params, web_search=web_search,
            attribution_headers=self._openrouter_attribution_headers,
            session=self.jchat_session_id,
            require_input=self.require_input,
            requested_protocol=getattr(self, "_routing_protocol", "openai-chat-completions"),
        )
        provider, cfg, pn, preset, _rule = router.route()
        return provider, cfg, pn, preset

    async def _shrink_images_if_needed(self) -> None:
        """请求体超限前降采样 base64 图片，避免上游 413（原地修改 self.messages）。"""
        body_bytes = getattr(self, "_raw_body_bytes", 0)
        if not body_bytes:
            try:
                body_bytes = len(json.dumps(self.data, ensure_ascii=False).encode("utf-8"))
            except Exception:
                return
        try:
            _, report = await asyncio.to_thread(
                shrink_images_in_messages, self.messages, body_bytes
            )
        except Exception:
            logger.exception("image budget shrink failed")
            return
        if not report:
            return
        self.data["_gateway_image_compression"] = report
        logger.info(
            "image budget: before=%.1fMB after~=%.1fMB hot=%d warm=%d hist=%d "
            "compressed=%d%s%s",
            report["body_bytes_before"] / 1048576,
            report.get("body_bytes_after_estimate", report["body_bytes_before"]) / 1048576,
            report.get("hot_images", 0),
            report.get("warm_images", 0),
            report.get("history_images", 0),
            report.get("compressed_images", 0),
            " second_pass" if report.get("second_pass") else "",
            " non_image_dominant" if report.get("non_image_body_too_large") else "",
        )

    async def process(self) -> Response:
        req = self._req_model; ws = self._requires_web_search(self.prompt)
        # 有图就治理：4K 硬限与轮次级压缩不能依赖客户端是否声明 require_input=image。
        if has_base64_images(self.messages):
            await self._shrink_images_if_needed()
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
                                 status="error", error_message=str(e), user_id=self.log_user_id,
                                 leaf_model=getattr(e, "leaf_model", ""))
            raise
