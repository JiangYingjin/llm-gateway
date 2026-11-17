"""OpenAI Responses 的传输策略计划。

协议层负责 Responses payload 与事件语义；本模块只根据通道配置和 session 状态决定使用
SSE/WS，以及首事件超时、首事件重试和 WS 空闲超时等传输策略。实际收发仍由
``transport.py`` / ``ws_transport.py`` 完成，便于后续把网络生命周期继续外移。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import AsyncIterator, Callable

import httpx

from ..events import Event, EventKind
from ..messages import reasoning_echo_gaps, responses_reasoning_echo
from ..secrets import RAWCHAT_API_KEY
from ..settings import OPENCODE_BASE_URL
from .transport import (
    FirstEventTimeoutError,
    HTTPTransport,
    SSETransport,
    TransportRequest,
    UpstreamHTTPError,
    aiter_first_event_timeout,
)
from .ws_transport import (
    WS_POOL,
    WebSocketPool,
    WebSocketTransport,
    is_ws_fallback,
    record_ws_fallback,
)

logger = logging.getLogger(__name__)


# 普通 Responses 上游可能需要较长时间处理工具定义和上下文；8 秒过短会把
# 正常的首事件延迟误判为失败。重试只保留一次，避免同一大请求被连续重放。
DEFAULT_TTFT_TIMEOUT = 20.0
DEFAULT_TTFT_RETRIES = 1
DEFAULT_WS_IDLE_TIMEOUT = 300.0


@dataclass(frozen=True)
class ResponsesTransportPlan:
    """一次 Responses 请求的不可变传输策略。"""

    kind: str
    ttft_timeout: float
    ttft_retries: int
    sse_connect_retries: int
    ws_idle_timeout: float
    auto_fallback: bool = False

    @classmethod
    def from_config(cls, config: dict, session: str | None = None) -> "ResponsesTransportPlan":
        oauth = bool(config.get("oauth_provider"))
        configured = config.get("transport") or ("auto" if oauth else "sse")
        use_ws = oauth and configured in ("websocket", "auto")
        if use_ws and configured == "auto" and session and is_ws_fallback(session):
            use_ws = False

        ttft_timeout = float(config.get("ttft_timeout") or DEFAULT_TTFT_TIMEOUT)
        if config.get("ttft_retries") is None:
            ttft_retries = 0 if oauth else DEFAULT_TTFT_RETRIES
        else:
            ttft_retries = int(config.get("ttft_retries"))

        return cls(
            kind="websocket" if use_ws else "sse",
            ttft_timeout=ttft_timeout,
            ttft_retries=ttft_retries,
            # Codex fetch/WS 建连由上游策略控制；普通 SSE 保留历史连接重试。
            sse_connect_retries=0 if oauth else 2,
            ws_idle_timeout=float(config.get("ws_idle_timeout") or DEFAULT_WS_IDLE_TIMEOUT),
            auto_fallback=bool(configured == "auto" and oauth),
        )


class ResponsesRequestBuilder:
    """构造 Responses HTTP/SSE 请求的共享传输描述。"""

    def __init__(
        self,
        *,
        session: str | None,
        credential_factory: Callable,
        user_agent_factory: Callable,
        default_base_url: str,
        api_key: str = RAWCHAT_API_KEY,
    ):
        self.session = session
        self._credential_factory = credential_factory
        self._user_agent_factory = user_agent_factory
        self._default_base_url = default_base_url
        self._api_key = api_key

    def build(
        self,
        config: dict,
        payload: dict,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        stream: bool,
        accept_event_stream: bool = False,
        include_channel_headers: bool = False,
        codex_defaults: bool = False,
    ) -> TransportRequest:
        request_payload = dict(payload)
        if model_name is not None:
            request_payload["model"] = model_name
        request_payload["stream"] = stream

        upstream_base = (base_url or config.get("base_url") or self._default_base_url).rstrip("/")
        upstream_path = config.get("path") or "/responses"
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path
        upstream_url = f"{upstream_base}{upstream_path}"

        headers = {"Content-Type": "application/json"}
        if include_channel_headers:
            headers.update(config.get("_channel_headers") or {})
        if accept_event_stream:
            headers["Accept"] = "text/event-stream"

        zstd_body: bytes | None = None
        if config.get("oauth_provider"):
            if codex_defaults:
                request_payload.setdefault("store", False)
                request_payload.setdefault("include", ["reasoning.encrypted_content"])
                request_payload.setdefault("text", {"verbosity": "low"})
                request_payload.setdefault("tool_choice", "auto")
                request_payload.setdefault("parallel_tool_calls", True)
                # Codex backend 当前不接受 Responses 公共字段 max_output_tokens。
                request_payload.pop("max_output_tokens", None)
            provider = self._credential_factory(config)
            headers.update(provider.auth_headers(config))
            headers["OpenAI-Beta"] = "responses=experimental"
            if accept_event_stream:
                headers["Accept"] = "text/event-stream"
            headers["User-Agent"] = self._user_agent_factory()
            headers["Accept-Encoding"] = "gzip, deflate"
            if self.session:
                headers["session-id"] = self.session
                headers["x-client-request-id"] = self.session
            if config.get("use_zstd"):
                try:
                    import zstandard
                except ModuleNotFoundError:
                    logger.warning(
                        "zstandard 未安装，Codex Responses 请求回退为未压缩 JSON"
                    )
                else:
                    zstd_body = zstandard.ZstdCompressor(level=3).compress(
                        json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
                    )
                    headers["Content-Encoding"] = "zstd"
        else:
            headers["Authorization"] = f"Bearer {config.get('api_key') or self._api_key}"
            # OpenCode Go 要求 x-opencode-session（与 chat completions 通道一致）
            if upstream_base == OPENCODE_BASE_URL:
                headers["x-opencode-session"] = self.session or "unknown"

        return TransportRequest(upstream_url, headers, request_payload, zstd_body)


class ResponsesRawRunner:
    """原生 Responses 请求运行器。

    原生 `/v1/responses` 透传需要保留客户端 payload，只改写模型和 stream 标志；
    认证头、请求压缩以及 HTTP/SSE 发送属于传输生命周期，不应继续由协议类维护。
    """

    def __init__(
        self,
        *,
        session: str | None,
        request_builder: ResponsesRequestBuilder,
    ):
        self.session = session
        self._request_builder = request_builder

    def prepare(
        self,
        config: dict,
        body: dict,
        *,
        stream: bool,
    ) -> tuple[dict, dict, str, dict, bytes | None]:
        """准备原生请求并返回兼容旧 facade 的五元组。"""
        model_name = config.get("model_name")
        if not model_name:
            raise ValueError("model_name is required in config")

        # 原生 Responses 透传也必须应用模型级 extra_body。否则 OpenRouter 的
        # provider.only / provider.order 只在 Chat 路径生效，Responses 请求会
        # 落回 OpenRouter 默认供应商选择，绕过模型配置中的路由约束。
        payload = dict(body)
        extra_body = config.get("extra_body")
        if isinstance(extra_body, dict):
            payload.update(extra_body)

        # 原生透传不经过 build_responses_input，需要在这里补 reasoning 回传兜底。
        # 只对显式声明该能力的叶子生效（如 ds/flash），避免给 OpenAI 官方等
        # 不要求回传的上游塞入多余 reasoning item。
        #
        # thinking 判定只认「实际发给上游的 payload」：实测 ds/flash:none 不带 reasoning
        # 字段时 DeepSeek 仍按默认开启思考并做该校验（同样 400），因此不能因为叶子配置
        # 写了 effort=none 就跳过；只有请求体显式 effort=none 才认为真的关闭了思考。
        if config.get("requires_reasoning_echo") and isinstance(payload.get("input"), list):
            reasoning = payload.get("reasoning")
            thinking = not (
                isinstance(reasoning, dict)
                and str(reasoning.get("effort") or "").lower() == "none"
            )
            if thinking:
                before = payload["input"]
                gaps = reasoning_echo_gaps(before)
                payload["input"] = responses_reasoning_echo(before, thinking=True)
                if gaps:
                    # 占位修补必须留痕：否则上游真实 reasoning 缺失会被静默掩盖，
                    # 日后排查「思考为什么是空的」无从下手。
                    logger.warning(
                        "reasoning_placeholder_injected leaf=%s channel=%s gaps=%d input_items=%d",
                        config.get("_leaf_model") or model_name,
                        config.get("channel") or "",
                        gaps,
                        len(payload["input"]),
                    )

        request = self._request_builder.build(
            config,
            payload,
            model_name=model_name,
            stream=stream,
            accept_event_stream=stream,
            include_channel_headers=True,
            codex_defaults=True,
        )
        return config, request.payload, request.url, request.headers, request.body

    async def stream(self, config: dict, body: dict) -> AsyncIterator[dict]:
        """发送原生 Responses 流并产出上游 JSON event（WS 优先，失败回落 SSE）。

        原生 `/v1/responses` 与 `/codex/responses` 的客户端（Codex CLI/桌面端）在
        ``transport=auto`` 的 OAuth 通道上优先走 WebSocket：同一 session 复用连接并
        用 ``previous_response_id`` 只发增量 input，省掉每轮的全量上传与上游 re-prefill。
        建连失败时同请求回落 SSE（与内部事件流路径的降级语义一致）。
        """
        config, payload, upstream_url, headers, zstd_body = self.prepare(
            config, body, stream=True,
        )
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None
        plan = ResponsesTransportPlan.from_config(config, self.session)
        # 只有拿到稳定 session 才走 WS：WS 的收益来自连接复用与 previous_response_id
        # 增量；无 session 时每轮都要新建/关闭 WS，反而比 SSE 的 keep-alive 池多一次
        # 握手，因此直接走 SSE。
        if plan.kind == "websocket" and self.session:
            async for chunk in self._stream_ws(
                payload, upstream_url, headers, plan, proxy,
            ):
                yield chunk
            return
        transport = SSETransport(
            proxy=proxy,
            connect_retries=0 if config.get("oauth_provider") else 2,
        )
        request = TransportRequest(upstream_url, headers, payload, zstd_body)
        async for chunk in transport.stream(request):
            yield chunk

    @staticmethod
    def _cached_body(ws_session, body: dict) -> dict:
        """增量请求体：非 input 字段一致且 input 前缀匹配时只发新增部分。

        任何失配（客户端换了 system/instructions、历史被改写、上下文被裁剪）都清掉
        continuation 并退回全量，避免 ``previous_response_id`` 指向不存在的上下文。
        """
        cont = ws_session.continuation
        if not cont or not cont.get("last_response_id"):
            return body

        def strip(d: dict) -> dict:
            return {k: v for k, v in d.items() if k not in ("input", "previous_response_id")}

        def same(a, b) -> bool:
            return json.dumps(a, ensure_ascii=False, sort_keys=True) == json.dumps(
                b, ensure_ascii=False, sort_keys=True
            )

        if not same(strip(body), strip(cont.get("last_request_body") or {})):
            ws_session.continuation = None
            return body
        current = body.get("input") or []
        baseline = list((cont.get("last_request_body") or {}).get("input") or []) + list(
            cont.get("last_response_items") or []
        )
        if len(current) < len(baseline) or not same(current[: len(baseline)], baseline):
            ws_session.continuation = None
            return body
        delta = current[len(baseline):]
        if not delta:
            ws_session.continuation = None
            return body
        return {**body, "previous_response_id": cont["last_response_id"], "input": delta}

    async def _stream_ws(
        self,
        payload: dict,
        upstream_url: str,
        headers: dict,
        plan: ResponsesTransportPlan,
        proxy,
    ) -> AsyncIterator[dict]:
        """原生 Responses WebSocket 流：帧即上游 JSON event，直接透传给客户端。"""
        ws_url = upstream_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        account_id = headers.get("chatgpt-account-id") or ""
        # WS 帧是 JSON 文本，不能带 HTTP 的编码/长度/协商头
        ws_headers = {
            k: v for k, v in headers.items()
            if k.lower() not in ("content-encoding", "content-length", "accept")
        }
        ws_headers["OpenAI-Beta"] = "responses_websockets=2026-02-06"
        if self.session:
            ws_headers["session-id"] = self.session
            ws_headers["x-client-request-id"] = self.session

        transport = WebSocketTransport(pool=WS_POOL)
        try:
            ws_session = await transport.connect(
                TransportRequest(ws_url, ws_headers, payload),
                session_id=self.session,
                account_id=account_id,
                proxy=proxy,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Codex WS 建连失败（session=%s），本次回落 SSE: %s", self.session, exc)
            if self.session:
                record_ws_fallback(self.session)
            WS_STATS["fallbacks"] += 1
            async for chunk in SSETransport(proxy=proxy, connect_retries=0).stream(
                TransportRequest(upstream_url, headers, payload)
            ):
                yield chunk
            return

        send_body = self._cached_body(ws_session, payload) if self.session else payload
        WS_STATS["requests"] += 1
        WS_STATS["delta_requests" if send_body.get("previous_response_id") else "full_requests"] += 1
        WS_STATS["connections_reused" if ws_session.reused else "connections_created"] += 1
        if _ws_debug_enabled():
            logger.warning(
                "Codex WS raw [%s] reuse=%s cont=%s prev=%s input_items=%s",
                self.session,
                ws_session.reused,
                bool(ws_session.continuation),
                bool(send_body.get("previous_response_id")),
                len(send_body.get("input") or []),
            )

        last_response_id = None
        last_output = None
        keep = True
        try:
            await transport.send(ws_session, send_body)
            async for chunk in transport.stream(ws_session, idle_timeout=plan.ws_idle_timeout):
                typ = str(chunk.get("type") or "")
                if typ in ("response.completed", "response.done"):
                    response = chunk.get("response") or {}
                    last_response_id = response.get("id")
                    last_output = response.get("output") or []
                yield chunk
                if typ in ("response.completed", "response.done", "response.incomplete"):
                    break
        except Exception as exc:  # noqa: BLE001
            keep = False
            ws_session.continuation = None
            logger.warning("Codex WS raw 流失败（session=%s）: %s", self.session, exc)
            raise
        finally:
            if keep and self.session and last_response_id and last_output is not None:
                ws_session.continuation = {
                    "last_request_body": payload,
                    "last_response_id": last_response_id,
                    "last_response_items": last_output,
                }
            transport.release(self.session, account_id, ws_session, keep=keep)

    async def call(
        self,
        config: dict,
        body: dict,
    ) -> tuple[int, dict, bytes, dict, str]:
        """发送原生 Responses 非流式请求并保留旧返回契约。"""
        config, payload, upstream_url, headers, zstd_body = self.prepare(
            config, body, stream=False,
        )
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None
        request = TransportRequest(upstream_url, headers, payload, zstd_body)
        status, response_headers, content = await HTTPTransport(proxy=proxy).request(request)
        return status, response_headers, content, payload, upstream_url


class ResponsesSSERunner:
    """OpenAI Responses SSE 请求运行器。

    运行器负责 Responses SSE 的认证头、请求压缩、连接重试、首事件重试和传输错误
    转换；协议层只注入 payload 构造与 JSON chunk→Event 的语义解析器。
    """

    def __init__(
        self,
        *,
        session: str | None,
        messages: list,
        tools: list,
        tool_choice: str,
        build_payload: Callable,
        iter_events: Callable,
        request_builder: ResponsesRequestBuilder,
        stream_log: Callable,
        upstream_error_type: type[Exception],
    ):
        self.session = session
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self._build_payload = build_payload
        self._iter_events = iter_events
        self._request_builder = request_builder
        self._stream_log = stream_log
        self._upstream_error_type = upstream_error_type

    async def run(
        self,
        config: dict,
        base_url: str,
        model_name: str,
        plan: ResponsesTransportPlan,
    ) -> AsyncIterator[Event]:
        payload = await self._build_payload(
            config, model_name, self.messages, self.tools, self.tool_choice,
            session=self.session,
        )
        request = self._request_builder.build(
            config,
            payload,
            base_url=base_url,
            stream=True,
            accept_event_stream=bool(config.get("oauth_provider")),
        )
        upstream_url = request.url
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None

        async def run_once() -> AsyncIterator[Event]:
            transport = SSETransport(
                proxy=proxy,
                connect_retries=plan.sse_connect_retries,
            )
            try:
                chunks = self._iter_events(
                    transport.stream_with_first_event_retry(
                        request,
                        first_event_timeout=plan.ttft_timeout,
                        first_event_retries=plan.ttft_retries,
                    ),
                    config=config,
                    model_name=model_name,
                    upstream_url=upstream_url,
                    payload=payload,
                )
                async for event in chunks:
                    yield event
            except UpstreamHTTPError as exc:
                error = f"OpenAIResponses API error ({exc.status}): {exc.body[:500]}"
                logger.error(error)
                self._stream_log(
                    "openai-responses", config, model_name, upstream_url, payload,
                    status_code=exc.status,
                    raw_events=[{"raw": exc.body[:2000]}],
                    error_message=error,
                )
                yield Event(EventKind.UPSTREAM_ERROR, error, None, {"phase": "before_emit"})

        try:
            while True:
                try:
                    async for event in run_once():
                        yield event
                    break
                except FirstEventTimeoutError as exc:
                    logger.warning(
                        "OpenAIResponses 首事件超时，传输层重试耗尽: %s", exc,
                    )
                    yield Event(
                        EventKind.UPSTREAM_ERROR,
                        f"上游 Responses 请求失败：{exc}",
                        None,
                        {"phase": "before_emit"},
                    )
                    self._stream_log(
                        "openai-responses", config, model_name, upstream_url, payload,
                        status_code=500,
                        error_message=str(exc),
                    )
                    return
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("OpenAIResponses 流式响应中断: %s", exc)
            yield Event(
                EventKind.UPSTREAM_ERROR,
                f"上游 Responses 请求失败：{exc}",
                None,
                {"phase": "before_emit"},
            )
            self._stream_log(
                "openai-responses", config, model_name, upstream_url, payload,
                status_code=500,
                error_message=str(exc),
            )
        except Exception as exc:
            if isinstance(exc, self._upstream_error_type):
                logger.warning("OpenAIResponses 流式响应中断: %s", exc)
                yield Event(
                    EventKind.UPSTREAM_ERROR,
                    f"上游 Responses 请求失败：{exc}",
                    None,
                    {"phase": "before_emit"},
                )
                self._stream_log(
                    "openai-responses", config, model_name, upstream_url, payload,
                    status_code=500,
                    error_message=str(exc),
                )
                return
            raise


class ResponsesTransportDispatcher:
    """按传输计划选择请求运行器，协议层不再直接分支 SSE/WS。

    ``transport=auto`` 的 WS 失败必须在同一次请求内降级到 SSE。此前这里只记录了
    session 级降级标记，却把 WS 的 ``UPSTREAM_ERROR`` 直接交给客户端，导致 Codex 在
    首个输出超过 TTFT（默认 8 秒）时看到“Codex WebSocket 请求失败”，下一次请求才
    可能走 SSE。只有在 WS 尚未产出可见内容时才允许重放到 SSE，避免已经部分输出后
    重复请求上游。
    """

    def __init__(self, *, sse_runner: ResponsesSSERunner,
                 websocket_runner: "ResponsesWebSocketRunner",
                 session: str | None):
        self._sse_runner = sse_runner
        self._websocket_runner = websocket_runner
        self._session = session

    async def run(
        self,
        config: dict,
        base_url: str,
        model_name: str,
        plan: ResponsesTransportPlan,
    ) -> AsyncIterator[Event]:
        if plan.kind != "websocket":
            if config.get("oauth_provider") and config.get("transport") == "auto" and self._session:
                logger.info("Codex WS 已降级或不可用（session=%s），走 SSE", self._session)
            async for event in self._sse_runner.run(config, base_url, model_name, plan):
                yield event
            return

        visible_output = False
        async for event in self._websocket_runner.run(config, base_url, model_name, plan):
            if event.kind in {
                EventKind.TEXT_DELTA,
                EventKind.REASONING_DELTA,
                EventKind.IMAGE_PART,
                EventKind.TOOL_CALL_START,
                EventKind.TOOL_CALL_DELTA,
                EventKind.TOOL_CALL_END,
            } and event.payload:
                visible_output = True

            if (
                plan.auto_fallback
                and not visible_output
                and event.kind is EventKind.UPSTREAM_ERROR
                and event.meta.get("phase") == "before_emit"
            ):
                logger.warning(
                    "Codex WS 首个输出失败，同请求降级 SSE（session=%s）: %s",
                    self._session,
                    event.payload,
                )
                fallback_plan = replace(plan, kind="sse")
                async for fallback_event in self._sse_runner.run(
                    config, base_url, model_name, fallback_plan,
                ):
                    yield fallback_event
                return

            yield event


# WS 传输观测（兼容 PROP-082/084 原有导出名）。计数由请求运行器维护，协议类不再
# 直接修改传输统计。
WS_STATS = {
    "requests": 0,
    "delta_requests": 0,
    "full_requests": 0,
    "connections_reused": 0,
    "connections_created": 0,
    "fallbacks": 0,
}


def _ws_debug_enabled() -> bool:
    """LLM_WS_DEBUG=1 时把 WS 复用/增量诊断提到 WARNING 级（默认仓库日志级别只到 WARNING）。"""
    import os

    return os.environ.get("LLM_WS_DEBUG", "").strip() not in ("", "0", "false", "False")

class ResponsesWebSocketRunner:
    """OpenAI Responses WebSocket 请求运行器。

    运行器拥有 WS 的连接、401 恢复、首事件超时、释放、统计和 auto fallback；协议层
    通过回调提供 Responses payload、事件解释和 continuation 编解码，不再承担传输策略。
    """

    def __init__(
        self,
        *,
        session: str | None,
        messages: list,
        tools: list,
        tool_choice: str,
        build_payload: Callable,
        build_cached_body: Callable,
        output_to_input_items: Callable,
        iter_events: Callable,
        credential_factory: Callable,
        request_id_factory: Callable,
        user_agent_factory: Callable,
        pool: WebSocketPool | None = None,
    ):
        self.session = session
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self._build_payload = build_payload
        self._build_cached_body = build_cached_body
        self._output_to_input_items = output_to_input_items
        self._iter_events = iter_events
        self._credential_factory = credential_factory
        self._request_id_factory = request_id_factory
        self._user_agent_factory = user_agent_factory
        self._pool = pool or WS_POOL

    async def run(
        self,
        config: dict,
        base_url: str,
        model_name: str,
        plan: ResponsesTransportPlan,
    ) -> AsyncIterator[Event]:
        auth_provider = self._credential_factory(config)
        auth_headers = auth_provider.auth_headers(config)
        account_id = auth_headers.get("chatgpt-account-id") or ""
        request_id = self._request_id_factory()
        ws_headers = {
            **auth_headers,
            "OpenAI-Beta": "responses_websockets=2026-02-06",
            "x-client-request-id": request_id,
            "session-id": request_id,
            "User-Agent": self._user_agent_factory(),
        }
        upstream_path = config.get("path") or "/codex/responses"
        if not upstream_path.startswith("/"):
            upstream_path = "/" + upstream_path
        ws_url = (
            base_url.replace("https://", "wss://").replace("http://", "ws://")
            + upstream_path
        )
        payload = await self._build_payload(
            config, model_name, self.messages, self.tools, self.tool_choice,
            session=self.session,
        )
        proxy = config.get("proxy")
        if proxy == "":
            proxy = None
        transport = WebSocketTransport(pool=self._pool)
        request = TransportRequest(ws_url, ws_headers, payload)

        def connect_fail_event(err: Exception) -> Event:
            logger.warning("Codex WS 建连失败（%s）: %s", self.session, err)
            if plan.auto_fallback:
                record_ws_fallback(self.session)
                WS_STATS["fallbacks"] += 1
            return Event(
                EventKind.UPSTREAM_ERROR,
                f"Codex WebSocket 建连失败：{err}",
                None,
                {"phase": "before_emit"},
            )

        try:
            ws_session = await transport.connect(
                request, session_id=self.session, account_id=account_id, proxy=proxy,
            )
        except Exception as exc:  # noqa: BLE001
            yield connect_fail_event(exc)
            return

        keep = True
        released = {"value": False}

        def release_once(keep_connection: bool) -> None:
            if released["value"]:
                return
            released["value"] = True
            transport.release(
                self.session, account_id, ws_session, keep=keep_connection,
            )

        try:
            send_body = (
                self._build_cached_body(ws_session, payload)
                if self.session else payload
            )
            # 诊断：logger.info 在默认 WARNING 级别下不可见，用 LLM_WS_DEBUG 显式打开
            ws_log = logger.warning if _ws_debug_enabled() else logger.debug
            ws_log(
                "Codex WS [%s] reuse=%s cont_before=%s prev=%s",
                self.session,
                ws_session.reused,
                bool(ws_session.continuation),
                bool(send_body.get("previous_response_id")),
            )
            WS_STATS["requests"] += 1
            if send_body.get("previous_response_id"):
                WS_STATS["delta_requests"] += 1
            else:
                WS_STATS["full_requests"] += 1
            if ws_session.reused:
                WS_STATS["connections_reused"] += 1
            else:
                WS_STATS["connections_created"] += 1

            request = TransportRequest(request.url, request.headers, send_body)
            await transport.send(ws_session, request)
            chunks = transport.stream(ws_session, idle_timeout=plan.ws_idle_timeout)
            events = aiter_first_event_timeout(
                self._iter_events(
                    chunks,
                    config=config,
                    model_name=model_name,
                    upstream_url=ws_url,
                    payload=payload,
                ),
                plan.ttft_timeout,
                error_message=f"Codex WS {plan.ttft_timeout:g}s 内未收到首个输出事件",
            )
            text_parts: list[str] = []
            tool_calls: list = []
            reasoning_parts: list[str] = []
            generation_id = ""
            async for event in events:
                if event.kind is EventKind.TEXT_DELTA and event.payload:
                    text_parts.append(str(event.payload))
                elif event.kind is EventKind.TOOL_CALL_END and event.payload:
                    tool_calls.append(event.payload)
                elif event.kind is EventKind.REASONING_DELTA and event.payload:
                    reasoning_parts.append(str(event.payload))
                elif event.kind is EventKind.GENERATION_ID and event.payload:
                    generation_id = str(event.payload)
                if event.kind is EventKind.DONE:
                    # 必须在 yield DONE 前写入 continuation 并释放，避免消费端 break
                    # 后 async generator 暂停在 yield 点导致连接长期 busy。
                    if self.session and generation_id:
                        ws_session.continuation = {
                            "last_request_body": payload,
                            "last_response_id": generation_id,
                            "last_response_items": self._output_to_input_items(
                                "".join(text_parts),
                                tool_calls,
                                "".join(reasoning_parts),
                            ),
                        }
                    release_once(True)
                yield event
        except Exception as exc:  # noqa: BLE001
            if ws_session.continuation:
                ws_session.continuation = None
            keep = False
            if plan.auto_fallback:
                record_ws_fallback(self.session)
                WS_STATS["fallbacks"] += 1
            logger.warning("Codex WS 流失败（%s）: %s", self.session, exc)
            yield Event(
                EventKind.UPSTREAM_ERROR,
                f"Codex WebSocket 请求失败：{exc}",
                None,
                {"phase": "before_emit"},
            )
        finally:
            release_once(keep)
