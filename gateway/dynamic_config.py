"""路由覆盖层（PROP-090）：cfg:route + TTL，跨蓝绿共享。

- 代码里的 `ROUTES[route].schedule` 是默认值；
- Redis 只存差异（完整 schedule），解析路径每请求读一次，无进程内缓存；
- TTL 到期自动回退代码默认值；`route reset` 立即回退。
"""
from __future__ import annotations

import datetime
import json
import logging
import time
from typing import Optional

from .redis import rd

logger = logging.getLogger(__name__)

ROUTE_KEY = "cfg:route"
ROUTE_AUDIT_KEY = "cfg:route:audit"
AUDIT_MAX = 100


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def get_route_override(route: str, now: Optional[float] = None) -> Optional[dict]:
    """读某路由的覆盖；不存在、非法或已过期返回 None。"""
    try:
        raw = rd.hget(ROUTE_KEY, route)
    except Exception as exc:
        logger.warning("读取路由覆盖失败 route=%s: %s", route, exc)
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    expires_at = float(payload.get("expires_at") or 0)
    t = time.time() if now is None else now
    if expires_at and t >= expires_at:
        return None
    return payload


def get_route_schedule(route: str, now: Optional[float] = None) -> Optional[dict]:
    payload = get_route_override(route, now)
    schedule = (payload or {}).get("schedule")
    return schedule if isinstance(schedule, dict) else None


def set_route_override(route: str, schedule: dict, ttl: Optional[float] = None,
                       by: str = "", reason: str = "") -> dict:
    if not isinstance(schedule, dict) or not schedule:
        raise ValueError("schedule 必须是非空 dict")
    if "_default" not in schedule:
        raise ValueError("schedule 必须包含 _default 槽位")
    for window, names in schedule.items():
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"schedule[{window}] 必须是字符串列表")
    payload = {"schedule": schedule, "by": by, "at": _now_iso(), "reason": reason}
    if ttl and ttl > 0:
        payload["expires_at"] = int(time.time() + ttl)
    rd.hset(ROUTE_KEY, route, json.dumps(payload, ensure_ascii=False))
    _audit({"action": "route_set", "route": route, **payload})
    return payload


def reset_route_override(route: str, by: str = "", reason: str = "") -> bool:
    removed = bool(rd.hdel(ROUTE_KEY, route))
    if removed:
        _audit({"action": "route_reset", "route": route, "by": by,
                "at": _now_iso(), "reason": reason})
    return removed


def list_route_overrides() -> dict[str, dict]:
    try:
        raw = rd.hgetall(ROUTE_KEY)
    except Exception as exc:
        logger.warning("列举路由覆盖失败: %s", exc)
        return {}
    out = {}
    for route, value in raw.items():
        try:
            out[route] = json.loads(value)
        except json.JSONDecodeError:
            out[route] = {"invalid": value}
    return out


def route_audit_log(limit: int = 20) -> list[dict]:
    try:
        items = rd.lrange(ROUTE_AUDIT_KEY, 0, max(limit, 1) - 1)
    except Exception as exc:
        logger.warning("读取路由审计失败: %s", exc)
        return []
    out = []
    for item in items:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError:
            out.append({"invalid": item})
    return out


def _audit(entry: dict) -> None:
    try:
        rd.lpush(ROUTE_AUDIT_KEY, json.dumps(entry, ensure_ascii=False))
        rd.ltrim(ROUTE_AUDIT_KEY, 0, AUDIT_MAX - 1)
    except Exception as exc:
        logger.warning("写路由审计失败: %s", exc)
