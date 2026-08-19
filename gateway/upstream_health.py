"""上游健康状态与冷却管理（PROP-030）。

Redis 持久化（key: up:<uid>:health），跨蓝绿双实例共享：
- 429 限速 / 5xx / 超时 → mark_failure：记冷却窗口（指数退避），
  优先采用上游 Retry-After 作为刷新时间（cooldown_until）。
- 冷却期内 is_healthy 为 False，路由不选该上游。
- 冷却到期后自动恢复可再试；成功后 mark_success 重置状态。
"""

from __future__ import annotations

import datetime
import logging
import re
import time

from .redis import rd
from .settings import (
    UP_HEALTH_ENABLED,
    UP_HEALTH_CACHE_PREFIX,
    UP_HEALTH_TTL,
    UP_INITIAL_WINDOW,
    UP_MAX_WINDOW,
)

logger = logging.getLogger(__name__)

_PREFIX = UP_HEALTH_CACHE_PREFIX + ":"


def _key(uid: str) -> str:
    return f"{_PREFIX}{uid}:health"


def _now() -> float:
    return time.time()


def is_healthy(uid: str, now: float | None = None) -> bool:
    """上游当前是否健康（无冷却 / 冷却已到期）。"""
    if not UP_HEALTH_ENABLED:
        return True
    try:
        t = now if now is not None else _now()
        h = rd.hgetall(_key(uid))
        if not h:
            return True
        cu = float(h.get("cooldown_until") or 0)
        return t >= cu
    except Exception:
        return True


def get_health(uid: str) -> dict:
    try:
        h = rd.hgetall(_key(uid)) or {}
        if not h:
            h["status"] = "healthy"  # 未观测 = 健康
            h["fail_count"] = "0"
        return h
    except Exception:
        return {"status": "healthy", "fail_count": "0"}


def _next_window(h: dict, now: float) -> float:
    prev = float(h.get("window") or 0)
    window = prev * 2 if prev else UP_INITIAL_WINDOW
    return min(window, UP_MAX_WINDOW)


# 上游 429 错误消息里的配额重置时刻（PROP-050.3 刷新时间记忆）。
# 例（方舟）："You have exceeded the 5-hour usage quota. It will reset at 2026-08-19 19:56:07 +0800 CST."
_RESET_AT_RE = re.compile(
    r"It will reset at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) ([+-]\d{4})"
)


def _parse_reset_at(reason: str) -> float | None:
    """从 429 错误消息里解析配额重置时刻（epoch 秒）。无则 None。"""
    m = _RESET_AT_RE.search(reason or "")
    if not m:
        return None
    dt_str, tz = m.group(1), m.group(2)
    try:
        dt = datetime.datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
        sign = 1 if tz[0] == "+" else -1
        off = sign * (int(tz[1:3]) * 60 + int(tz[3:]))
        tzinfo = datetime.timezone(datetime.timedelta(minutes=off))
        return dt.replace(tzinfo=tzinfo).timestamp()
    except Exception:
        return None


def mark_failure(uid: str, reason: str = "", retry_after: float | None = None,
                 now: float | None = None) -> dict:
    """记录一次上游失败：进入冷却。retry_after 优先；否则若错误含配额重置时刻则精确等待到重置点。"""
    if not UP_HEALTH_ENABLED:
        return {}
    try:
        t = now if now is not None else _now()
        h = rd.hgetall(_key(uid)) or {}
        fail_count = int(h.get("fail_count") or 0) + 1
        window = _next_window(h, t)
        reset_at = _parse_reset_at(reason) if retry_after is None else None
        if retry_after and retry_after > 0:
            cooldown_until = t + retry_after
            window = retry_after
        elif reset_at and reset_at > t:
            # PROP-050.3：精确等待到配额重置时刻（如方舟 5h/周限制），而非盲目指数退避
            cooldown_until = reset_at
            window = max(UP_INITIAL_WINDOW, int(reset_at - t))
        else:
            cooldown_until = t + window
        data = {
            "status": "cooling",
            "fail_count": str(fail_count),
            "last_error": (reason or "")[:300],
            "cooldown_until": str(int(cooldown_until)),
            "retry_after": str(int(retry_after or 0)),
            "window": str(int(window)),
            "last_seen": str(int(t)),
        }
        rd.hset(_key(uid), mapping=data)
        rd.expire(_key(uid), max(UP_HEALTH_TTL, int(window) + 60))
        logger.warning("上游 %s 进入冷却 %.0fs（第 %s 次失败）: %s", uid, window, fail_count, reason[:200])
        return data
    except Exception as e:
        logger.warning("upstream_health.mark_failure 失败: %s", e)
        return {}


def mark_success(uid: str) -> None:
    """记录一次成功：重置冷却状态（fail_count/window/cooldown_until 归零）。"""
    if not UP_HEALTH_ENABLED:
        return
    try:
        _key_ = _key(uid)
        if not rd.exists(_key_):
            return
        rd.hset(_key_, mapping={
            "status": "healthy",
            "fail_count": "0",
            "cooldown_until": "0",
            "retry_after": "0",
            "window": "0",
            "last_seen": str(int(_now())),
        })
        rd.expire(_key_, UP_HEALTH_TTL)
    except Exception as e:
        logger.warning("upstream_health.mark_success 失败: %s", e)


def cooldown_until(uid: str) -> float:
    """上游冷却到期时间戳（未冷却/无记录返回 0）。"""
    try:
        return float(rd.hget(_key(uid), "cooldown_until") or 0)
    except Exception:
        return 0.0


def record_refresh(uid: str, refresh_at: float) -> None:
    """主动记录刷新时间（PROP-050 配额/订阅重置场景）。"""
    try:
        rd.hset(_key(uid), mapping={
            "cooldown_until": str(int(refresh_at)),
            "status": "cooling",
            "last_seen": str(int(_now())),
        })
    except Exception as e:
        logger.warning("upstream_health.record_refresh 失败: %s", e)
