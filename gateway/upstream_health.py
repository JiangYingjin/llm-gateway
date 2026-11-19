"""通道健康状态与冷却管理（PROP-030，PROP-070 后 key 用 channel:<name>）。

Redis 持久化（key: channel:<name>:health），跨蓝绿双实例共享：
- 429 限速 / 5xx / 超时 → mark_failure：记冷却窗口（指数退避），
  优先采用上游 Retry-After 作为刷新时间（cooldown_until）。
- 冷却期内 is_healthy 为 False，路由不选该通道。
- 冷却到期后自动恢复可再试；成功后 mark_success 重置状态。

兼容：旧 key up:<uid>:health 在迁移期仍可读（is_healthy/cooldown_until 回退），
写入一律用新 key channel:<name>:health。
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

_PREFIX = "channel:"  # PROP-070：健康状态 key 从 up:<uid> 迁移到 channel:<name>
_EP_PREFIX = "ep:"    # PROP-090：端点级健康（最小失败单元）
_LEGACY_PREFIX = UP_HEALTH_CACHE_PREFIX + ":"  # 旧 up:<uid> 前缀，迁移期回退读


def _key(uid: str) -> str:
    return f"{_PREFIX}{uid}:health"


def _ep_key(uid: str) -> str:
    return f"{_EP_PREFIX}{uid}:health"


def _ep_legacy_key(uid: str) -> str:
    return f"{_LEGACY_PREFIX}{uid}:health"


def _now() -> float:
    return time.time()


def _read_hash_key(key: str, legacy_key: str | None = None) -> dict:
    h = rd.hgetall(key)
    if h:
        return h
    return rd.hgetall(legacy_key) if legacy_key else {}


def _read_hash(uid: str) -> dict:
    """读健康哈希：优先新 key，回退旧 key（迁移兼容）。"""
    return _read_hash_key(_key(uid), _legacy_key(uid))


def is_healthy(uid: str, now: float | None = None) -> bool:
    """通道当前是否健康（无冷却 / 冷却已到期）。"""
    if not UP_HEALTH_ENABLED:
        return True
    try:
        t = now if now is not None else _now()
        h = _read_hash(uid)
        if not h:
            return True
        cu = float(h.get("cooldown_until") or 0)
        return t >= cu
    except Exception:
        return True


def is_endpoint_healthy(ep: str, now: float | None = None) -> bool:
    """端点当前是否健康（无冷却 / 冷却已到期）。"""
    if not UP_HEALTH_ENABLED:
        return True
    try:
        t = now if now is not None else _now()
        h = _read_hash_key(_ep_key(ep))
        if not h:
            return True
        return t >= float(h.get("cooldown_until") or 0)
    except Exception:
        return True


def get_health(uid: str) -> dict:
    try:
        h = _read_hash(uid)
        if not h:
            h = {"status": "healthy", "fail_count": "0"}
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
    """记录一次通道失败：进入冷却。"""
    return _mark_failure_key(_key(uid), uid, reason, retry_after, now)


def mark_endpoint_failure(ep: str, reason: str = "", retry_after: float | None = None,
                          now: float | None = None) -> dict:
    """记录一次端点失败：只冷却该端点，不污染整条通道。"""
    return _mark_failure_key(_ep_key(ep), ep, reason, retry_after, now)


def _mark_failure_key(key: str, uid: str, reason: str = "",
                      retry_after: float | None = None,
                      now: float | None = None) -> dict:
    if not UP_HEALTH_ENABLED:
        return {}
    try:
        t = now if now is not None else _now()
        h = _read_hash_key(key)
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
        rd.hset(key, mapping=data)
        rd.expire(key, max(UP_HEALTH_TTL, int(window) + 60))
        if key.startswith("channel:"):
            _clean_legacy(uid)
        logger.warning("上游 %s 进入冷却 %.0fs（第 %s 次失败）: %s", uid, window, fail_count, reason[:200])
        return data
    except Exception as e:
        logger.warning("upstream_health.mark_failure 失败: %s", e)
        return {}


def _clean_legacy(uid: str) -> None:
    """迁移期：写入新 key 后清除旧 up:<uid> key，避免残留误导。"""
    try:
        rd.delete(_legacy_key(uid))
    except Exception:
        pass


def mark_success(uid: str) -> None:
    """记录一次成功：重置通道冷却状态。"""
    _mark_success_key(_key(uid))


def mark_endpoint_success(ep: str) -> None:
    """记录一次成功：重置端点冷却状态。"""
    _mark_success_key(_ep_key(ep))


def _mark_success_key(key: str) -> None:
    if not UP_HEALTH_ENABLED:
        return
    try:
        if not rd.exists(key):
            return
        rd.hset(key, mapping={
            "status": "healthy",
            "fail_count": "0",
            "cooldown_until": "0",
            "retry_after": "0",
            "window": "0",
            "last_seen": str(int(_now())),
        })
        rd.expire(key, UP_HEALTH_TTL)
    except Exception as e:
        logger.warning("upstream_health.mark_success 失败: %s", e)


def cooldown_until(uid: str) -> float:
    """通道冷却到期时间戳（未冷却/无记录返回 0）。"""
    try:
        return float(_read_hash(uid).get("cooldown_until") or 0)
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
        _clean_legacy(uid)
    except Exception as e:
        logger.warning("upstream_health.record_refresh 失败: %s", e)
