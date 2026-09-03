"""请求执行器（PROP-083 P4）：failover 决策集中 + 错误分类。

把「候选序列 → 逐个尝试 → 失败切换」收口为 RequestExecutor，供流式 gen 与非流式路径共用；
消费端不再各自维护 failover 逻辑。next() 首次返回路由层已 resolve 的候选（保持现状语义），
后续按 PROP-060 得分序返回下一个未尝试且健康的候选。
"""

from __future__ import annotations

from typing import Callable, Optional

from .providers.channel import CHANNELS
from .routing import score
from .affinity import set as affinity_set
from .upstream_health import is_healthy as up_is_healthy
from .router import resolve_and_merge


def next_failover(base_cfg: dict, tried: set, affinity_key: Callable[[], Optional[str]]) -> Optional[tuple]:
    """按 PROP-060 得分序，找下一个未尝试且健康的候选。返回 (cfg, provider_name) 或 None。

    与 resolve_and_merge 同源：首选失败（429/5xx）后，按「成本×时段×配额」序切下一个。
    """
    upstreams = base_cfg.get("upstreams") or []
    ordered = sorted(((score(uid), uid) for uid in upstreams if uid not in tried), key=lambda x: -x[0])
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
        ak = affinity_key()
        if ak:
            affinity_set(base_cfg.get("model_name") or "", ak, uid)
        return cfg, ch.provider
    return None


def classify_upstream_error(message: str, status: Optional[int] = None) -> str:
    """错误分类（P4 诊断辅助；failover 决策仍保持「before_emit 一律切换」的现状语义）。

    返回 'quota'（用量/限流，通常不值得重试，应冷却）/ 'retryable'（5xx 瞬时，值得切候选）
    / 'permanent'（4xx 请求类，切候选也大概率失败）。
    """
    m = (message or "").lower()
    if status == 429 or any(k in m for k in ("rate_limit", "usage_limit", "quota", "insufficient_quota")):
        return "quota"
    if status is not None and 500 <= status < 600:
        return "retryable"
    return "permanent"


class RequestExecutor:
    """请求候选序列执行器。next() 返回 (provider, cfg, provider_name) 或 None（无候选）。

    - 首次：返回路由层已 resolve 的候选（first_provider/first_cfg，不重建）
    - 后续：next_failover 按得分序返回未尝试且健康的候选（create_provider 重建 + provider_name）
    - tried 在内部维护（与消费端共享同一序列的尝试记录）
    """

    def __init__(
        self,
        first_provider: object,
        first_cfg: dict,
        base_cfg: dict,
        create_provider: Callable[[str, dict], object],
        affinity_key: Callable[[], Optional[str]],
        tried: Optional[set] = None,
    ):
        self._pending_first = (first_provider, first_cfg)
        self.base_cfg = base_cfg
        self.create_provider = create_provider
        self.affinity_key = affinity_key
        self.tried = tried if tried is not None else set()

    def next(self) -> Optional[tuple]:
        """下一个候选 (provider, cfg, provider_name)；无候选返回 None。"""
        if self._pending_first is not None:
            prov, cfg = self._pending_first
            self._pending_first = None
            pn = None
        else:
            nxt = next_failover(self.base_cfg, self.tried, self.affinity_key)
            if nxt is None:
                return None
            cfg, pn = nxt
            prov = self.create_provider(pn, cfg)
        uid = cfg.get("_upstream_id") or ""
        if uid:
            self.tried.add(uid)
        return prov, cfg, pn
