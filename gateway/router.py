"""声明式模型路由（PROP-083 P1）：把 chat.py 的 _route_* 收敛为规则表驱动。

- RouteRule：一条路由规则（默认协议 / 回退通道 / 特殊标记）
- resolve_and_merge(cfg, affinity_key)：按 PROP-010/020/030/060 选活跃上游并合入 config
  （从 chat.py 抽出，供 ModelRouter 与 failover 共用）
- ModelRouter.route()：模型名 → (provider, cfg, provider_name, preset, rule)
  新增上游 = 加 RouteRule + MODEL_CONFIGS 条目，不写 Python 路由方法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .providers.registry import DEFAULT_PROTOCOL, create_provider
from .providers.context import ProtocolContext
from .settings import (
    MODEL_CONFIGS,
    resolve_alias,
    ARK_CODING_BASE_URL,
    ARK_JIANGYJ_API_KEY,
    OPENCODE_BASE_URL,
)
from .providers.channel import CHANNELS
from .routing import choose, score
from .affinity import set as affinity_set
from .upstream_health import is_healthy as up_is_healthy
from .secrets import OPENCODE_API_KEY


@dataclass(frozen=True)
class RouteRule:
    """一条路由规则。prefix 匹配在 ModelRouter.route 内分发；本类只描述业务差异。

    - default_protocol / default_cfg：模型名未命中 MODEL_CONFIGS 时的回退
    - join_key：True → 配置 key = f"{匹配前缀}/{mk}"；False → 直接用 mk（rawchat）
    - force_channel：命中配置时强制通道（rawchat 前缀 → rawchat）
    - preset_model：未命中配置时强制模型 key（jyjcx → flash）
    - gemini_fallback：未命中且模型名含 gemini → GeminiProtocol（simple）
    - web_search：jyjcx 的 web_search 处理（按命中后协议决定：gemini 走 GeminiProtocol / ark 设 use_web_search）
    """

    default_protocol: str = DEFAULT_PROTOCOL
    default_cfg: dict = field(default_factory=dict)
    join_key: bool = True
    force_channel: Optional[str] = None
    preset_model: Optional[str] = None
    gemini_fallback: bool = False
    web_search: bool = False


def resolve_and_merge(cfg: dict, affinity_key: Callable[[], Optional[str]]) -> tuple:
    """按 PROP-010/020/030/060 选择活跃上游并合入 config。返回 (cfg, provider_name)。

    - 候选列表优先取亲和命中的健康上游（PROP-020）；
    - 否则按 PROP-060 动态得分（成本×时段×配额×健康）选最高分；
    - 全部不可用时取最近到期的（尽力而为）。
    """
    upstreams = cfg.get("upstreams")
    if not upstreams:
        # 无候选上游：用显式 protocol/provider，缺省回落到 DEFAULT_PROTOCOL
        pn = cfg.get("protocol") or cfg.get("provider") or DEFAULT_PROTOCOL
        return cfg, pn
    model = cfg.get("model_name") or ""
    ak = affinity_key()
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


class ModelRouter:
    """声明式路由表。route() 返回 (provider, cfg, provider_name, preset, rule)。"""

    # 前缀 → 规则（prefix 分发在 _match；这里按业务差异定义）
    RULES: dict[str, RouteRule] = {
        "": RouteRule(join_key=False, gemini_fallback=True),  # 无前缀（simple）：直接用 mk 查配置 + gemini 探测
        "jyj.cx": RouteRule(join_key=False, preset_model="flash", web_search=True),
        "rawchat": RouteRule(default_protocol="openai-responses", join_key=False, force_channel="rawchat"),
        "aicm": RouteRule(default_protocol="openai-responses"),
        "codex": RouteRule(default_protocol="openai-responses", join_key=True),  # PROP-081/084：ChatGPT 订阅（codex/luna 等独立配置）
        "ds": RouteRule(default_protocol="openai-responses"),
        "ark": RouteRule(
            default_protocol="openai-chat-completions",
            default_cfg={"base_url": ARK_CODING_BASE_URL, "api_key": ARK_JIANGYJ_API_KEY, "proxy": ""},
        ),
        "oc": RouteRule(
            default_protocol="openai-chat-completions",
            default_cfg={"base_url": OPENCODE_BASE_URL, "api_key": OPENCODE_API_KEY, "proxy": ""},
        ),
        "or": RouteRule(),
    }

    def __init__(
        self,
        req: str,
        msgs: list,
        tools: list,
        tool_choice: str,
        prompt: str = "",
        params: Optional[dict] = None,
        web_search: bool = False,
        attribution_headers: Optional[dict] = None,
        affinity_key: Callable[[], Optional[str]] = lambda: None,
        session: Optional[str] = None,
    ):
        self.req = req
        self.msgs = msgs
        self.tools = tools
        self.tool_choice = tool_choice
        self.prompt = prompt
        self.params = params or {}
        self.web_search = web_search
        self.attribution_headers = attribution_headers
        self._affinity_key = affinity_key
        # P2c：统一 ProtocolContext，供 create_provider 构造任何协议
        self._ctx = ProtocolContext(messages=msgs, tools=tools, tool_choice=tool_choice,
                                    prompt=prompt, attribution_headers=attribution_headers,
                                    session=session)

    # ---- 前缀分发 ----
    def _match(self, low: str) -> RouteRule | None:
        if "jyj.cx" in low:
            return self.RULES["jyj.cx"]
        if low in ("rawchat", "openai-responses"):
            return self.RULES["rawchat"]
        if low == "aicm":
            return self.RULES["aicm"]
        if low == "codex":
            return self.RULES["codex"]
        if low == "ds":
            return self.RULES["ds"]
        if low == "ark" or low.startswith("ark-"):
            return self.RULES["ark"]
        if low == "oc":
            return self.RULES["oc"]
        if low == "or":
            return self.RULES["or"]
        return None

    def _lookup(self, key_prefix: str, mk: str, rule: RouteRule) -> Optional[str]:
        """查 MODEL_CONFIGS（经 alias）。复刻旧 _route_* 的查找语义。"""
        if rule.join_key:
            key = f"{key_prefix}/{mk}"
            a = resolve_alias(key)
            return a if a in MODEL_CONFIGS else (key if key in MODEL_CONFIGS else None)
        a = resolve_alias(mk)
        return a if a in MODEL_CONFIGS else (mk if mk in MODEL_CONFIGS else None)

    def _make_provider(self, protocol: str, cfg: dict):
        """构造 provider（统一经 registry.create_provider + ProtocolContext）。"""
        return create_provider(protocol, self._ctx)

    def _route_config(self, ck: str, key_prefix: str, rule: RouteRule):
        """命中 MODEL_CONFIGS：合入 params → resolve_and_merge → 构造 provider。"""
        cfg = dict(MODEL_CONFIGS[ck])
        cfg.update(self.params)
        if rule.force_channel and isinstance(cfg.get("channel"), str) and cfg.get("channel") != rule.force_channel:
            cfg["channel"] = rule.force_channel
        cfg, pn = resolve_and_merge(cfg, self._affinity_key)
        provider = self._make_provider(pn, cfg)
        if rule.web_search and self.web_search:
            if pn == "ark":
                cfg["use_web_search"] = True
            elif pn != "gemini":
                provider = create_provider("gemini", self._ctx)
        return provider, cfg, pn, ck, rule

    def _route_fallback(self, mk: str, rule: RouteRule):
        """未命中 MODEL_CONFIGS：gemini 探测或默认协议 + 回退通道字段。"""
        if rule.gemini_fallback and "gemini" in mk:
            cfg = {"model_name": mk}
            cfg.update(self.params)
            return create_provider("gemini", self._ctx), cfg, "gemini", "", rule
        cfg = {"model_name": mk}
        cfg.update(rule.default_cfg)
        cfg.update(self.params)
        pn = rule.default_protocol
        provider = self._make_provider(pn, cfg)
        return provider, cfg, pn, "", rule

    def route(self):
        """模型名 → (provider, cfg, provider_name, preset, rule)。"""
        req = self.req
        if "/" not in req:
            rule = self.RULES[""]
            mk = req
            key_prefix = ""
        else:
            f, s = req.split("/", 1)
            low = f.lower()
            matched = self._match(low)
            if matched is None:
                # 有 "/" 但前缀未知：原始兜底（完整 req 走 openai-chat），复刻旧 _route_request 末行
                cfg = {"model_name": req}
                cfg.update(self.params)
                return self._make_provider("openai-chat-completions", cfg), cfg, "openai-chat-completions", "", self.RULES[""]
            rule = matched
            mk = s
            key_prefix = low

        if rule.preset_model:
            mk = resolve_alias(mk) or mk
            if self._lookup(key_prefix, mk, rule) is None:
                mk = rule.preset_model

        ck = self._lookup(key_prefix, mk, rule)
        if ck is not None:
            return self._route_config(ck, key_prefix, rule)
        return self._route_fallback(mk, rule)
