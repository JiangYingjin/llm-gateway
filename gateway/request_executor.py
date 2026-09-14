"""请求执行器（PROP-083 P4）：failover 决策集中 + 错误分类。

把「候选序列 → 逐个尝试 → 失败切换」收口为 RequestExecutor，供流式 gen 与非流式路径共用；
消费端不再各自维护 failover 逻辑。next() 首次返回路由层已 resolve 的候选（保持现状语义），
后续按 PROP-060 得分序返回下一个未尝试且健康的候选。
"""

from __future__ import annotations

from typing import Callable, Optional

from .providers.channel import CHANNELS, resolve_channel
from .routing import score
from .affinity import set as affinity_set
from .upstream_health import is_healthy as channel_is_healthy
from .settings import MODEL_CONFIGS
from .router import filter_candidates_by_input


def next_failover(base_cfg: dict, tried: set, affinity_key: Callable[[], Optional[str]],
                  require_input: Optional[str] = None) -> Optional[tuple]:
    """按得分顺序寻找下一个未尝试且健康的叶子候选。"""
    candidates = filter_candidates_by_input(base_cfg.get("candidates") or [], require_input)
    ordered = sorted(((score(leaf), leaf) for leaf in candidates if leaf not in tried), key=lambda x: -x[0])
    for _, leaf in ordered:
        leaf_cfg = MODEL_CONFIGS.get(leaf)
        if not leaf_cfg:
            continue
        channel_id = leaf_cfg.get("channel")
        if not channel_id or channel_id not in CHANNELS or not channel_is_healthy(channel_id):
            continue
        cfg = resolve_channel(dict(leaf_cfg))
        cfg["_leaf_model"] = leaf
        ak = affinity_key()
        if ak:
            affinity_set(base_cfg.get("model_name") or "", ak, leaf)
        return cfg, cfg.get("protocol") or cfg.get("provider")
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
        require_input: Optional[str] = None,
    ):
        self.require_input = require_input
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
            nxt = next_failover(self.base_cfg, self.tried, self.affinity_key, self.require_input)
            if nxt is None:
                return None
            cfg, pn = nxt
            prov = self.create_provider(pn, cfg)
        leaf = cfg.get("_leaf_model") or ""
        if leaf:
            self.tried.add(leaf)
        return prov, cfg, pn
