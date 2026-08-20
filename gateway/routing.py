"""策略路由（PROP-060）：动态得分选择通道。

score(uid) = cost_factor × time_factor × quota_factor × health
- health：PROP-030（冷却=0 直接排除）
- 会话亲和（PROP-020）优先：健康且可用的亲和通道直接复用（避免缓存 miss）
- 全部不可用时尽力而为（选最近到期）

得分因子全部来自 Channel 配置（CHANNELS 注册表，PROP-070），改配置不改代码。
候选列表（如 dsv4f 的 upstreams）即 CHANNELS 的 key。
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


def _quota_factor(uid: str) -> float:
    """配额余量因子（PROP-060）：读 Redis channel:<uid>:quota 的剩余比例，低于阈值降权。"""
    ch = CHANNELS.get(uid)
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


def score(uid: str) -> float:
    """通道当前得分。健康是硬门槛（冷却=0），其余因子相乘。"""
    ch = CHANNELS.get(uid)
    if ch is None:
        return 0.0
    if not up_is_healthy(uid):
        return 0.0
    # getattr 兜底：兼容测试用 SimpleNamespace 或旧对象（无策略字段）
    cost = getattr(ch, "cost_level", 0.5)
    return cost * _time_factor(ch) * _quota_factor(uid)


def choose(upstreams: list[str], affinity_model: str, affinity_key: Optional[str]) -> tuple[str, str]:
    """从候选列表选出上游。返回 (uid, reason)。

    - 亲和优先：pinned 且得分>0 → 直接复用（避免缓存 miss）
    - 否则 argmax(score)，且 score>0
    - 全部 score<=0（都冷却/无配额）→ 尽力而为选最近到期
    """
    # 1. 亲和优先
    if affinity_key:
        pinned = aff.get(affinity_model, affinity_key)
        if pinned in upstreams and score(pinned) > 0:
            return pinned, "affinity"

    # 2. 得分排序
    scored = sorted(((score(uid), uid) for uid in upstreams), key=lambda x: -x[0])
    if scored and scored[0][0] > 0:
        return scored[0][1], f"score={scored[0][0]:.3f}"

    # 3. 全部不可用 → 最近到期（尽力而为）
    if upstreams:
        return min(upstreams, key=up_cooldown_until), "all-cooled-fallback"
    raise ValueError("no upstreams")


# 启动校验（PROP-010/070）：MODEL_CONFIGS 引用的路由候选必须是已注册的 CHANNELS 通道
from .settings import MODEL_CONFIGS  # noqa: E402  (延迟 import 避免与 providers.channel 的循环)

for _mk, _cfg in MODEL_CONFIGS.items():
    for _uid in _cfg.get("upstreams", []):
        if _uid not in CHANNELS:
            raise ValueError(
                f"MODEL_CONFIGS[{_mk}] 引用了未注册的通道候选: {_uid}（应在 CHANNELS 注册表定义）"
            )
