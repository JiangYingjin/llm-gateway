"""策略路由（PROP-060）：在叶子模型候选中动态选择。

score(leaf_model) = cost_factor × time_factor × quota_factor × health
- health：PROP-030（冷却=0 直接排除）
- 会话亲和（PROP-020）优先：健康且可用的亲和通道直接复用（避免缓存 miss）
- 全部不可用时尽力而为（选最近到期）

得分因子全部来自 Channel 配置（CHANNELS 注册表，PROP-070），改配置不改代码。
候选列表是 MODEL_CONFIGS 中的叶子模型名；选择评分读取叶子的 channel。
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from .providers.channel import CHANNELS
from .upstream_health import is_healthy as up_is_healthy, cooldown_until as up_cooldown_until
from . import affinity as aff

logger = logging.getLogger(__name__)

_PROTOCOL_FAMILY = {
    "openai-chat": "openai-chat",
    "openai-chat-completions": "openai-chat",
    "openai-responses": "openai-responses",
    "openai-images": "openai-images",
    "gemini": "gemini",
}


def _time_factor(ch) -> float:
    """按当前时刻（服务器本地时区）返回时段偏好因子。

    支持跨零点窗口（如 "18:00-08:00"）：start > end 时按「>= start 或 <= end」判定。
    """
    windows = getattr(ch, "time_windows", None)
    if not windows:
        return 1.0
    hm = time.strftime("%H:%M")
    for window, factor in windows.items():
        if window == "_default":
            continue
        try:
            start, end = window.split("-")
        except ValueError:
            continue
        inside = (start <= hm <= end) if start <= end else (hm >= start or hm <= end)
        if inside:
            return float(factor)
    return float(windows.get("_default", 1.0))


def _leaf_channel(leaf_model: str):
    from .settings import MODEL_CONFIGS
    cfg = MODEL_CONFIGS.get(leaf_model) or {}
    return CHANNELS.get(cfg.get("channel"))


def _leaf_channel_id(leaf_model: str) -> str:
    from .settings import MODEL_CONFIGS
    return str((MODEL_CONFIGS.get(leaf_model) or {}).get("channel") or "")


def _quota_factor(leaf_model: str) -> float:
    """按叶子模型的 channel 读取配额余量因子。"""
    uid = _leaf_channel_id(leaf_model)
    ch = _leaf_channel(leaf_model)
    threshold = getattr(ch, "quota_threshold", 0.0) if ch else 0.0
    if not threshold:
        return 1.0
    try:
        from .redis import rd
        used = float(rd.hget(f"channel:{uid}:quota", "used") or 0)
        total = float(rd.hget(f"channel:{uid}:quota", "total") or 0)
        if total <= 0:
            return 1.0
        remain = 1 - used / total
        if remain <= 0:
            return 0.0
        # 阈值以下线性降权
        return min(1.0, remain / threshold)
    except Exception as e:
        logger.warning("quota_factor 失败 %s: %s", uid, e)
        return 1.0


def _protocol_factor(leaf_model: str, requested_protocol: Optional[str]) -> float:
    """同协议优先，但不把跨协议候选从 failover 集合中删除。"""
    if not requested_protocol:
        return 1.0
    from .settings import MODEL_CONFIGS
    cfg = MODEL_CONFIGS.get(leaf_model) or {}
    leaf_protocol = cfg.get("protocol") or cfg.get("provider")
    requested_family = _PROTOCOL_FAMILY.get(requested_protocol, requested_protocol)
    leaf_family = _PROTOCOL_FAMILY.get(leaf_protocol, leaf_protocol)
    if requested_family == leaf_family:
        return 1.0
    # 兼容转换仍是合法兜底，只在候选评分中承担可解释的降权。
    return 0.65


def score(leaf_model: str, requested_protocol: Optional[str] = None) -> float:
    """叶子模型当前得分；可按客户端协议优先同协议叶子。"""
    channel_id = _leaf_channel_id(leaf_model)
    ch = _leaf_channel(leaf_model)
    if ch is None or not up_is_healthy(channel_id):
        return 0.0
    cost = getattr(ch, "cost_level", 0.5)
    return cost * _time_factor(ch) * _quota_factor(leaf_model) * _protocol_factor(
        leaf_model, requested_protocol,
    )


def choose(
    candidates: list[str], affinity_model: str, affinity_key: Optional[str],
    requested_protocol: Optional[str] = None, weights: Optional[dict] = None,
) -> tuple[str, str]:
    """从叶子候选中选出一个，返回 (leaf_model, reason)。

    weights：按叶子的相对偏好乘数（默认 1.0），来自策略模型配置或时段覆盖，
    用来表达「同一别名下愿意为某条叶子多付多少」这类策略，而不改动通道级 cost_level。
    """
    w = weights or {}

    def _score(leaf: str) -> float:
        return score(leaf, requested_protocol) * float(w.get(leaf, 1.0) or 0.0)

    if affinity_key:
        pinned = aff.get(affinity_model, affinity_key)
        if pinned in candidates and _score(pinned) > 0:
            return pinned, "affinity"
    scored = sorted(((_score(leaf), leaf) for leaf in candidates), key=lambda x: -x[0])
    if scored and scored[0][0] > 0:
        leaf = scored[0][1]
        reason = f"score={scored[0][0]:.3f}"
        if w and float(w.get(leaf, 1.0)) != 1.0:
            reason += f",w={float(w[leaf]):.2f}"
        if requested_protocol:
            reason += f",protocol={requested_protocol}"
        return leaf, reason
    if candidates:
        return min(candidates, key=lambda leaf: up_cooldown_until(_leaf_channel_id(leaf))), "all-cooled-fallback"
    raise ValueError("no candidates")


# 启动校验：路由候选必须是已注册叶子模型，且叶子必须声明有效 channel。
from .settings import MODEL_CONFIGS  # noqa: E402

for _mk, _cfg in MODEL_CONFIGS.items():
    for _leaf in _cfg.get("candidates", []):
        _leaf_cfg = MODEL_CONFIGS.get(_leaf)
        if not _leaf_cfg or "candidates" in _leaf_cfg or _leaf_cfg.get("channel") not in CHANNELS:
            raise ValueError(f"MODEL_CONFIGS[{_mk}] 引用了无效叶子候选: {_leaf}")
