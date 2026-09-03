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


def _time_factor(ch) -> float:
    """按当前时刻（服务器本地时区）返回时段偏好因子。"""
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
        if start <= hm <= end:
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


def score(leaf_model: str) -> float:
    """叶子模型当前得分；健康、配额状态按其 channel 共享。"""
    channel_id = _leaf_channel_id(leaf_model)
    ch = _leaf_channel(leaf_model)
    if ch is None or not up_is_healthy(channel_id):
        return 0.0
    cost = getattr(ch, "cost_level", 0.5)
    return cost * _time_factor(ch) * _quota_factor(leaf_model)


def choose(candidates: list[str], affinity_model: str, affinity_key: Optional[str]) -> tuple[str, str]:
    """从叶子候选中选出一个，返回 (leaf_model, reason)。"""
    if affinity_key:
        pinned = aff.get(affinity_model, affinity_key)
        if pinned in candidates and score(pinned) > 0:
            return pinned, "affinity"
    scored = sorted(((score(leaf), leaf) for leaf in candidates), key=lambda x: -x[0])
    if scored and scored[0][0] > 0:
        return scored[0][1], f"score={scored[0][0]:.3f}"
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
