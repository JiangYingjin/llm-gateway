"""DeepSeek 官方 count_tokens（Anthropic 兼容面）。

DeepSeek 没在 OpenAI 兼容面提供计数端点，但 Anthropic 兼容面下的
``POST /anthropic/v1/messages/count_tokens`` 可用（2026-12-04 实测 200）：
按官方 tokenizer 返回 ``input_tokens``，并计入 system、tools 与图片。
本地 ``token_estimation`` 继续用于非 DeepSeek 模型与上游失败时的回退。
"""

from __future__ import annotations

import logging

from .http_client import get_client
from .modelcfg import ENDPOINTS, ROUTES, VARIANTS, resolve_alias
from .secrets import DEEPSEEK_API_KEY

logger = logging.getLogger(__name__)

DEEPSEEK_COUNT_URL = "https://api.deepseek.com/anthropic/v1/messages/count_tokens"
_TIMEOUT = 10.0
_OFFICIAL_MODELS = ("deepseek-flash", "deepseek-v4-pro")


def upstream_model(name: str) -> str | None:
    """把网关模型名映射成 DeepSeek 官方模型名；非 DeepSeek 族返回 None。

    官方名直传；其余按别名/变体解析到端点或路由，再从叶子中找
    ``channel == "deepseek"`` 的 model_name。路由取所有时段槽位的并集，
    不受当前时段与端点健康状态影响（count_tokens 不占 chat 路由）。
    """
    name = (name or "").strip() or "main"
    if name in _OFFICIAL_MODELS or name.startswith("deepseek-"):
        return name

    base = resolve_alias(name)
    if base not in ENDPOINTS and base not in ROUTES:
        root, _, suffix = base.rpartition(":")
        if suffix in VARIANTS:
            base = resolve_alias(root)

    if base in ENDPOINTS:
        names = [base]
    elif base in ROUTES:
        route = ROUTES[base]
        source = ROUTES.get(route["derived_from"], {}) if "derived_from" in route else route
        names = [n for slot in (source.get("schedule") or {}).values() for n in slot]
    else:
        return None

    for ep_name in names:
        ep = ENDPOINTS.get(ep_name) or {}
        if ep.get("channel") == "deepseek" and ep.get("model_name"):
            return ep["model_name"]
    return None


async def count_anthropic_tokens(payload: dict) -> int | None:
    """向 DeepSeek 官方 count_tokens 发起计数；不可用时返回 None。

    payload 为 Anthropic Messages 格式；只透传 model/system/messages/tools，
    避免把网关扩展字段（user_id/use_memory 等）带给上游。
    """
    model = upstream_model(payload.get("model", ""))
    if not model or not DEEPSEEK_API_KEY:
        return None
    messages = payload.get("messages") or []
    if not messages:
        return None  # 上游要求至少一条消息，空列表交给本地估算（0）

    body = {"model": model, "messages": messages}
    if payload.get("system"):
        body["system"] = payload["system"]
    if payload.get("tools"):
        body["tools"] = payload["tools"]

    try:
        resp = await get_client(proxy=None).post(
            DEEPSEEK_COUNT_URL,
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
            json=body,
            timeout=_TIMEOUT,
        )
        if resp.status_code != 200:
            logger.warning(
                "deepseek count_tokens HTTP %s: %s", resp.status_code, resp.text[:300]
            )
            return None
        tokens = resp.json().get("input_tokens")
        return int(tokens) if isinstance(tokens, (int, float)) else None
    except Exception as e:  # noqa: BLE001
        logger.warning("deepseek count_tokens failed: %s", e)
        return None