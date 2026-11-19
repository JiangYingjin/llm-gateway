"""名字 → 有序端点计划（纯解析）。

Resolve 只做四件事：
1. 别名跟随 + 变体拆分；
2. 取路由当前时段的有序端点（schedule），或从父路由投影（view）；
3. 按请求约束（图像输入）和端点健康过滤；
4. 把端点物化成 provider 可消费的 cfg。

除 Redis 只读（健康/覆盖）外无副作用；执行器只按返回顺序尝试，不再重排。
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from . import dynamic_config as dyn
from . import upstream_health as uh
from .modelcfg import (
    ALIASES, ENDPOINTS, ROUTES, VARIANTS, matches, resolve_alias,
)
from .providers.channel import resolve_channel
from .settings import TEXT_ONLY, model_proxy

logger = logging.getLogger(__name__)

_PROTOCOL_FAMILY = {
    "openai-chat": "openai-chat",
    "openai-chat-completions": "openai-chat",
    "openai-responses": "openai-responses",
    "openai-images": "openai-images",
    "gemini": "gemini",
}


class UnknownModel(ValueError):
    """名字既不是端点、路由，也不是可解析的变体/别名。"""


def _split(name: str) -> tuple[str, str]:
    """返回 (base, variant)。先看整名（支持以 `:high` 结尾的端点），再拆变体。"""
    full = resolve_alias(name)
    if full in ENDPOINTS or full in ROUTES:
        return full, ""
    base, _, suffix = name.rpartition(":")
    if suffix in VARIANTS:
        b = resolve_alias(base)
        if b in ENDPOINTS or b in ROUTES:
            return b, suffix
    return full, ""


def _pick_slot(schedule: dict, now: float) -> str:
    hm = time.strftime("%H:%M", time.localtime(now))
    for window in schedule:
        if window == "_default":
            continue
        try:
            start, end = window.split("-")
        except ValueError:
            continue
        inside = (start <= hm <= end) if start <= end else (hm >= start or hm <= end)
        if inside:
            return window
    return "_default"


def _slot_names(route_name: str, now: float) -> list[str]:
    route = ROUTES[route_name]
    override = dyn.get_route_schedule(route_name, now)
    schedule = override or route.get("schedule") or {}
    slot = _pick_slot(schedule, now)
    names = schedule.get(slot)
    if names is None and slot != "_default":
        names = schedule.get("_default")
    return list(names or [])


def _route_names(base: str, now: float) -> tuple[list[str], str]:
    route = ROUTES.get(base)
    if route is None:
        return [base], ""
    if "derived_from" in route:
        parent = route["derived_from"]
        names = _slot_names(parent, now)
        return [n for n in names if matches(ENDPOINTS[n], route["where"])], f"view={parent}"
    slot = _pick_slot(dyn.get_route_schedule(base, now) or route.get("schedule") or {}, now)
    return _slot_names(base, now), f"slot={slot}"


def _healthy(endpoint: str) -> bool:
    fn = getattr(uh, "is_endpoint_healthy", None)
    return fn(endpoint) if fn else uh.is_healthy(endpoint)


def _supports_input(ep: dict, require_input: Optional[str]) -> bool:
    if not require_input:
        return True
    return require_input in (ep.get("input_modalities") or TEXT_ONLY)


def _select_protocol(cfg: dict, requested_protocol: Optional[str]) -> str:
    default = cfg.get("protocol") or cfg.get("provider") or "openai-chat-completions"
    channel_protocols = cfg.get("_channel_protocols")
    if not channel_protocols or not requested_protocol:
        return default
    req_family = _PROTOCOL_FAMILY.get(requested_protocol, requested_protocol)
    for proto in channel_protocols:
        if _PROTOCOL_FAMILY.get(proto, proto) == req_family:
            return proto
    return default


def _leaf_responses_protocol(cfg: dict, requested_protocol: Optional[str]) -> Optional[str]:
    pref = cfg.get("_responses_protocol")
    if not pref or not requested_protocol:
        return requested_protocol
    if _PROTOCOL_FAMILY.get(requested_protocol, requested_protocol) != "openai-responses":
        return requested_protocol
    return pref


def materialize(name: str, ep: dict, variant: Optional[dict], params: Optional[dict],
                requested_protocol: Optional[str], max_tokens: Optional[int]) -> dict:
    cfg = {k: v for k, v in ep.items()
           if k not in ("provider", "family", "variants", "internal")}
    cfg["_leaf_model"] = name
    cfg = resolve_channel(cfg)

    if ep.get("provider"):
        extra = dict(cfg.get("extra_body") or {})
        prov = dict(extra.get("provider") or {})
        prov["only"] = [ep["provider"]]
        prov["allow_fallbacks"] = False
        extra["provider"] = prov
        cfg["extra_body"] = extra
    if ep.get("provider_order"):
        extra = dict(cfg.get("extra_body") or {})
        prov = dict(extra.get("provider") or {})
        prov["order"] = list(ep["provider_order"])
        prov["allow_fallbacks"] = False
        extra["provider"] = prov
        cfg["extra_body"] = extra

    if ep.get("channel") == "openrouter" and "proxy" not in ep:
        cfg["proxy"] = model_proxy(cfg.get("model_name") or cfg.get("openrouter_model_name") or "")

    if variant:
        cfg = {**cfg, **variant}

    if params:
        cfg.update({k: v for k, v in params.items() if v is not None})

    req_max = (params or {}).get("max_tokens") if params else None
    if req_max is None:
        req_max = max_tokens
    ep_max = ep.get("max_tokens")
    if ep_max and req_max:
        cfg["max_tokens"] = min(int(req_max), int(ep_max))
    elif ep_max:
        cfg["max_tokens"] = int(ep_max)
    elif req_max:
        cfg["max_tokens"] = int(req_max)
    else:
        cfg.pop("max_tokens", None)

    protocol = _select_protocol(cfg, _leaf_responses_protocol(cfg, requested_protocol))
    cfg["protocol"] = protocol
    return cfg


def resolve(name: str, *, require_input: Optional[str] = None,
            requested_protocol: Optional[str] = "openai-chat-completions",
            max_tokens: Optional[int] = None, params: Optional[dict] = None,
            now: Optional[float] = None) -> list[dict]:
    """名字 → 有序 cfg 列表。无候选时返回空列表（调用方报错）。"""
    t = time.time() if now is None else now
    base, variant_name = _split(name)
    if base not in ENDPOINTS and base not in ROUTES:
        raise UnknownModel(f"未知模型: {name}")
    names, prefix = _route_names(base, t)
    overlay = VARIANTS.get(variant_name) if variant_name else None
    out: list[dict] = []
    for idx, ep_name in enumerate(names):
        ep = ENDPOINTS[ep_name]
        if not _supports_input(ep, require_input):
            continue
        if not _healthy(ep_name):
            continue
        cfg = materialize(ep_name, ep, overlay, params, requested_protocol, max_tokens)
        reason = ",".join(filter(None, [prefix, f"i={idx}"]))
        if variant_name:
            reason += f",variant={variant_name}"
        cfg["routing_reason"] = reason
        out.append(cfg)
    return out


def is_registered(name: str) -> bool:
    try:
        base, variant = _split(name)
    except Exception:
        return False
    if base in ENDPOINTS or base in ROUTES:
        return variant in VARIANTS if variant else True
    return False


# ── 元信息（/v1/models、目录校验）─────────────────────────────────────
def _names_for_meta(name: str) -> list[str]:
    base, _ = _split(name)
    route = ROUTES.get(base)
    if route is None:
        return [base] if base in ENDPOINTS else []
    if "derived_from" in route:
        parent = ROUTES[route["derived_from"]]
        return [n for n in parent.get("schedule", {}).get("_default", [])
                if matches(ENDPOINTS[n], route["where"])]
    return list(route.get("schedule", {}).get("_default", []))


def input_modalities_of(name: str) -> list:
    out: list = []
    for n in _names_for_meta(name):
        for m in ENDPOINTS[n].get("input_modalities") or TEXT_ONLY:
            if m not in out:
                out.append(m)
    return out or list(TEXT_ONLY)


def output_modalities_of(name: str) -> list:
    out: list = []
    for n in _names_for_meta(name):
        for m in ENDPOINTS[n].get("output_modalities") or ("text",):
            if m not in out:
                out.append(m)
    return out or ["text"]


def supports_image_input(name: str) -> bool:
    return "image" in input_modalities_of(name)


def reasoning_of(name: str) -> dict:
    declared = [ENDPOINTS[n].get("reasoning") or {} for n in _names_for_meta(name)]
    variants: list = []
    any_enabled = False
    default = None
    for r in declared:
        if not r or r.get("enabled") is False:
            continue
        any_enabled = True
        eff = r.get("effort")
        if eff and eff not in variants:
            variants.append(eff)
        if default is None:
            default = eff
    if not any_enabled:
        return {"enabled": False}
    out = {"enabled": True}
    if variants:
        out["variants"] = variants
        out["defaultVariant"] = default or variants[0]
    return out
