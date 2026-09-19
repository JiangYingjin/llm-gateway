"""OpenAI Responses 的传输策略计划。

协议层负责 Responses payload 与事件语义；本模块只根据通道配置和 session 状态决定使用
SSE/WS，以及首事件超时、首事件重试和 WS 空闲超时等传输策略。实际收发仍由
``transport.py`` / ``ws_transport.py`` 完成，便于后续把网络生命周期继续外移。
"""

from __future__ import annotations

from dataclasses import dataclass

from .ws_transport import is_ws_fallback


DEFAULT_TTFT_TIMEOUT = 8.0
DEFAULT_TTFT_RETRIES = 8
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

