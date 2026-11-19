"""声明式模型路由（PROP-083 P1）：把 chat.py 的 _route_* 收敛为规则表驱动。

- RouteRule：一条路由规则（默认协议 / 回退通道 / 特殊标记）
- resolve_and_merge(cfg, affinity_key)：按 PROP-010/020/030/060 选活跃上游并合入 config
  （从 chat.py 抽出，供 ModelRouter 与 failover 共用）
- ModelRouter.route()：模型名 → (provider, cfg, provider_name, preset, rule)
  新增上游 = 加 RouteRule + MODEL_CONFIGS 条目，不写 Python 路由方法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .providers.registry import DEFAULT_PROTOCOL, create_provider
from .providers.context import ProtocolContext
from .settings import (
    MODEL_CONFIGS,
    input_modalities_of,
    resolve_alias,
)
from .providers.channel import resolve_channel
from .resolver import is_registered, resolve


@dataclass(frozen=True)
class RouteRule:
    """一条路由规则。prefix 匹配在 ModelRouter.route 内分发；本类只描述业务差异。

    - default_protocol / default_cfg：模型名未命中 MODEL_CONFIGS 时的回退
    - join_key：True → 配置 key = f"{匹配前缀}/{mk}"；False → 直接用 mk（rawchat）
    - force_channel：命中配置时强制通道（rawchat 前缀 → rawchat）
    - preset_model：未命中配置时强制模型 key（jyjcx → flash）
    - gemini_fallback：未命中且模型名含 gemini → GeminiProtocol（simple）
    - web_search：jyjcx 的 web_search 处理（按命中后协议决定：gemini 走 GeminiProtocol，其余走兼容层）
    """

    default_protocol: str = DEFAULT_PROTOCOL
    default_cfg: dict = field(default_factory=dict)
    join_key: bool = True
    force_channel: Optional[str] = None
    preset_model: Optional[str] = None
    gemini_fallback: bool = False
    web_search: bool = False


def filter_candidates_by_input(candidates: list, require_input: Optional[str]) -> list:
    """按请求所需输入模态过滤候选。

    require_input="image" 时只保留 input_modalities 含 image 的叶子，避免图片请求被
    路由或故障切换落到纯文本叶子——那会因上游「忽略图片」而静默降级（比报错更糟）。
    过滤后为空则回退原候选：宁可让上游明确报错，也不让请求无候选可用。
    """
    if not require_input:
        return list(candidates)
    kept = [c for c in candidates if require_input in input_modalities_of(c)]
    return kept or list(candidates)


def _select_protocol(leaf_cfg: dict, requested_protocol: Optional[str]) -> str:
    """按客户端请求协议选择叶子的实际执行协议。

    Phase 4 叶子级双协议：当通道声明了多个可用协议（_channel_protocols）时，
    优先匹配客户端请求的协议族；无匹配则回退到叶子默认协议。
    """
    default = leaf_cfg.get("protocol") or leaf_cfg.get("provider") or DEFAULT_PROTOCOL
    channel_protocols = leaf_cfg.get("_channel_protocols")
    if not channel_protocols or not requested_protocol:
        return default
    from .resolver import _PROTOCOL_FAMILY
    req_family = _PROTOCOL_FAMILY.get(requested_protocol, requested_protocol)
    for proto in channel_protocols:
        if _PROTOCOL_FAMILY.get(proto, proto) == req_family:
            return proto
    return default


def _leaf_responses_protocol(leaf_cfg: dict, requested_protocol: Optional[str]) -> Optional[str]:
    """叶子声明的 Responses 接入偏好优先于通道双协议匹配。

    `_responses_protocol` 是叶子物理属性：某些上游的 Responses 实现并不流式（例如
    OpenRouter 的 `/responses` 桥接会把 function_call 参数聚合成单个 delta），
    必须经 Chat 兼容层接入才能拿到增量事件。策略别名（kilo→dsv4f→or/dsv4f）
    先选叶子再选协议，若只按客户端请求协议匹配通道双协议，会丢失叶子声明并退回
    原生 Responses。这里在选协议前统一收口，只在客户端请求 Responses 族时生效。
    """
    pref = leaf_cfg.get("_responses_protocol")
    if not pref or not requested_protocol:
        return requested_protocol
    from .resolver import _PROTOCOL_FAMILY
    if _PROTOCOL_FAMILY.get(requested_protocol, requested_protocol) != "openai-responses":
        return requested_protocol
    return pref


def resolve_and_merge(cfg: dict, affinity_key: Optional[Callable] = None,
                      require_input: Optional[str] = None,
                      requested_protocol: Optional[str] = None) -> tuple:
    """兼容入口：名字 → resolver 计划首项。

    `affinity_key` 仅为旧调用方保留，已不参与选择（PROP-090 删除会话亲和）。
    名字取 `_route_model` / `_leaf_model`；无法解析时退回旧式直接叶子展开。
    """
    name = cfg.get("_route_model") or cfg.get("_leaf_model") or ""
    if not name and cfg.get("candidates"):
        name = cfg["candidates"][0]
    if name:
        try:
            plan = resolve(
                name, require_input=require_input, requested_protocol=requested_protocol,
                max_tokens=cfg.get("max_tokens"),
            )
            if plan:
                leaf = plan[0]
                leaf["candidates"] = [c.get("_leaf_model") for c in plan]
                leaf["_plan"] = plan[1:]
                return leaf, leaf["protocol"]
        except Exception:
            pass
    # 过渡期：动态注册/合成 cfg（测试、旧扩展）不在 modelcfg 里，按候选顺序直接物化。
    if cfg.get("candidates"):
        plan = []
        for candidate in cfg["candidates"]:
            leaf_cfg = MODEL_CONFIGS.get(candidate)
            if not leaf_cfg:
                continue
            item = resolve_channel(dict(leaf_cfg))
            item["_leaf_model"] = candidate
            for key in ("reasoning", "max_tokens", "pricing", "modalities", "tools_mode"):
                if key not in cfg:
                    continue
                if key == "max_tokens":
                    item[key] = min(cfg[key], item.get(key, cfg[key]))
                else:
                    item[key] = cfg[key]
            pn = _select_protocol(item, _leaf_responses_protocol(item, requested_protocol))
            item["protocol"] = pn
            plan.append(item)
        if plan:
            leaf = plan[0]
            leaf["candidates"] = [c.get("_leaf_model") for c in plan]
            leaf["_plan"] = plan[1:]
            return leaf, leaf["protocol"]
    # 过渡期兜底：未注册的直接叶子（合成配置、测试 fixture）仍按通道展开。
    cfg = resolve_channel(dict(cfg))
    pn = _select_protocol(cfg, _leaf_responses_protocol(cfg, requested_protocol))
    cfg["protocol"] = pn
    return cfg, pn


class ModelRouter:
    """声明式路由表。route() 返回 (provider, cfg, provider_name, preset, rule)。"""

    # 前缀 → 规则（prefix 分发在 _match；这里按业务差异定义）
    RULES: dict[str, RouteRule] = {
        "": RouteRule(join_key=False, gemini_fallback=True),  # 无前缀（simple）：直接用 mk 查配置 + gemini 探测
        "jyj.cx": RouteRule(join_key=False, preset_model="flash", web_search=True),
        # 2026-11-19 全量停用 rawchat / aicm：前缀规则一并注释。
        # "rawchat": RouteRule(default_protocol="openai-responses", join_key=False, force_channel="rawchat"),
        # "aicm": RouteRule(default_protocol="openai-responses"),
        "codex": RouteRule(default_protocol="openai-responses", join_key=True),  # PROP-081/084：ChatGPT 订阅（codex/luna 等独立配置）
        "ds": RouteRule(default_protocol="openai-responses"),
        # 2026-11-19 全量停用 ark / oc：前缀规则一并注释。
        # "ark": RouteRule(...),
        # "oc": RouteRule(...),
        # 2026-11-19 全量停用 kimi：前缀规则一并注释。
        # "kimi": RouteRule(default_protocol="openai-responses"),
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
        require_input: Optional[str] = None,
        requested_protocol: Optional[str] = "openai-chat-completions",
    ):
        self.req = req
        self.require_input = require_input
        self.requested_protocol = requested_protocol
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
        # 2026-11-19 全量停用 rawchat / aicm：前缀匹配一并注释。
        # if low in ("rawchat", "openai-responses"):
        #     return self.RULES["rawchat"]
        # if low == "aicm":
        #     return self.RULES["aicm"]
        if low == "codex" or low.startswith("codex-"):
            return self.RULES["codex"]
        if low == "ds":
            return self.RULES["ds"]
        # 2026-11-19 全量停用 ark / oc：前缀匹配一并注释。
        # if low == "ark" or low.startswith("ark-"):
        #     return self.RULES["ark"]
        # if low == "oc":
        #     return self.RULES["oc"]
        # 2026-11-19 全量停用 kimi：前缀匹配一并注释。
        # if low == "kimi":
        #     return self.RULES["kimi"]
        if low == "or":
            return self.RULES["or"]
        return None

    def _lookup(self, key_prefix: str, mk: str, rule: RouteRule) -> Optional[str]:
        """查 MODEL_CONFIGS（经 alias）。复刻旧 _route_* 的查找语义。"""
        if rule.join_key:
            key = f"{key_prefix}/{mk}"
            a = resolve_alias(key)
            return a if a in MODEL_CONFIGS else (key if key in MODEL_CONFIGS else None)
        scoped = resolve_alias(f"{key_prefix}/{mk}") if key_prefix else ""
        if scoped in MODEL_CONFIGS:
            return scoped
        a = resolve_alias(mk)
        return a if a in MODEL_CONFIGS else (mk if mk in MODEL_CONFIGS else None)

    def _make_provider(self, protocol: str, cfg: dict):
        """构造 provider（统一经 registry.create_provider + ProtocolContext）。"""
        return create_provider(protocol, self._ctx)

    def _route_config(self, ck: str, key_prefix: str, rule: RouteRule):
        """命中已注册名字：resolver 生成有序计划，取首项构造 provider。"""
        plan = resolve(
            ck, require_input=self.require_input,
            requested_protocol=self.requested_protocol,
            max_tokens=self.params.get("max_tokens"),
            params=self.params,
        )
        if not plan:
            raise ValueError(f"模型 {ck} 当前无可用端点（全部冷却或能力不匹配）")
        cfg = plan[0]
        cfg["candidates"] = [c.get("_leaf_model") for c in plan]
        cfg["_plan"] = plan[1:]
        cfg["_route_model"] = ck
        pn = cfg["protocol"]
        provider = self._make_provider(pn, cfg)
        if rule.web_search and self.web_search and pn != "gemini":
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
                # 有 "/" 且前缀未知时，先允许已注册模型以完整叶子名直连。
                # 例如 google-csjiangyj/gemini-3.8-flash:high 的前缀不是路由前缀，
                # 但完整键存在于 MODEL_CONFIGS，必须走其声明的 CPA Responses 通道。
                rule = self.RULES[""]
                ck = self._lookup("", req, rule)
                if ck is not None:
                    return self._route_config(ck, "", rule)
                # 未配置的完整模型名仍保留原始兜底（openai-chat）。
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
        # 变体名（如 luna-fast:high）不一定在兼容视图里；只要 resolver 认识就走计划。
        if is_registered(self.req):
            return self._route_config(self.req, key_prefix, rule)
        return self._route_fallback(mk, rule)
