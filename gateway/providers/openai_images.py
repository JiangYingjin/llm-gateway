"""OpenAI Images API 协议（PROP-079 扩展）：Codex 原生图像直连契约。

Codex 客户端把 ``image_gen.imagegen`` 工具落成**客户端侧**的单次 HTTP 调用：
    POST {provider.base_url}/images/generations
    POST {provider.base_url}/images/edits          （JSON images:[{image_url|file_id}]）
它不是 Responses hosted tool，模型只负责返回 function_call，像素由客户端自己拉取。

与 chat / responses 协议的关键差异：
- 非流式、单轮、请求与响应都是完整 JSON（图片以 b64_json 返回）；
- 没有 token 级增量，所以执行形态对齐 ``RequestExecutor.execute_call``（原生 Responses
  非流式同样走这条路），failover 语义完全复用；
- 通道端点由 ``images_path`` 决定（codex → /codex/images，官方 → /images）。

这里只做「协议 + 传输」：URL / 鉴权头 / 超时 / 代理 / 原始响应，不解释业务字段。
参数透传由适配器负责（保持 Codex 原生字段原样上行）。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import httpx

from .channel import resolve_channel
from .context import ProtocolContext
from ..credentials import build_credential_provider
from ..http_client import get_client
from .openai_responses import _pi_user_agent

logger = logging.getLogger(__name__)

DEFAULT_IMAGES_PATH = "/images"
DEFAULT_IMAGES_TIMEOUT = 300.0
# Codex 客户端会带上这两个追踪头；网关向上游原样传递可保留上游排障链路。
PASSTHROUGH_REQUEST_HEADERS = (
    "x-codex-image-turn-id",
    "x-codex-turn-metadata",
    "session-id",
)
PASSTHROUGH_RESPONSE_HEADERS = (
    "x-codex-imagegen-request-id",
    "x-request-id",
)


class ImagesFacadeError(RuntimeError):
    """叶子协议不支持 Images 调用（属网关内部能力缺口，不应记上游故障）。"""


class OpenAIImagesProtocol:
    """Images API 协议：一次完整调用，返回原始 HTTP 结果。"""

    def __init__(self, ctx: Optional[ProtocolContext] = None):
        self.ctx = ctx

    async def image_call(
        self,
        config: dict,
        kind: str,
        payload: dict,
        *,
        extra_headers: Optional[dict] = None,
    ) -> tuple[int, dict, bytes, dict, str, float]:
        """执行一次 images 调用。

        返回 ``(status, headers, body, payload, upstream_url, ttft)``；``ttft`` 是
        发出请求到收到上游响应头的秒数（Images 是非流式，通常≈总耗时，与既有
        chat 图像模型「首块即整图」的 TTFT 语义一致）。
        """
        config = resolve_channel(dict(config))
        base_url = (config.get("base_url") or "").rstrip("/")
        prefix = config.get("images_path") or DEFAULT_IMAGES_PATH
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        upstream_url = f"{base_url}{prefix}/{kind}"

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(config.get("_channel_headers") or {})
        if config.get("oauth_provider"):
            headers.update(build_credential_provider(config).auth_headers(config))
            headers["User-Agent"] = _pi_user_agent()
        else:
            headers["Authorization"] = f"Bearer {config.get('api_key') or ''}"
        for name in PASSTHROUGH_REQUEST_HEADERS:
            value = (extra_headers or {}).get(name)
            if value:
                headers[name] = value

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        timeout = httpx.Timeout(
            connect=10.0,
            read=float(config.get("images_timeout") or DEFAULT_IMAGES_TIMEOUT),
            write=60.0,
            pool=10.0,
        )
        client = get_client(config.get("proxy"))
        started = time.time()
        # 用 stream() 而非 post()：拿到响应头即记录 TTFT，再读完 body；
        # 否则只能得到总耗时，Django 日志页的 TTFT 列会一直是空。
        async with client.stream(
            "POST", upstream_url, content=body, headers=headers, timeout=timeout,
        ) as resp:
            ttft = round(max(0.0, time.time() - started), 3)
            content = await resp.aread()
            status = resp.status_code
            resp_headers = dict(resp.headers)
        logger.info(
            "images upstream: %s status=%s bytes=%s ttft=%ss",
            upstream_url, status, len(content), ttft,
        )
        return status, resp_headers, content, payload, upstream_url, ttft


def as_images_provider(provider: Any) -> OpenAIImagesProtocol:
    """能力外观：把任意叶子统一成 Images 能力。

    路由候选可能混入 chat/gemini 叶子；这里用与 responses_facade 相同的方式降级，
    错误消息含「无法驱动」会被 ``is_internal_capability_error`` 识别为内部缺口，
    从而不写通道冷却、不发叶子故障通知。
    """
    if hasattr(provider, "image_call"):
        return provider
    raise ImagesFacadeError(
        f"无法驱动 {type(provider).__name__}：该叶子不支持 openai-images 协议"
    )
