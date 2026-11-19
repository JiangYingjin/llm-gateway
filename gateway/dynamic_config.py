"""模型配置的运行时覆盖层（Redis 持久化，跨蓝绿双实例共享）。

为什么需要：`provider.order` 等路由配置写在 settings.py 的 MODEL_CONFIGS 里，
进程启动时加载，改动只能走蓝绿部署（约 40s）。突发 429/上游限流时这段等待
不可接受，因此把「可变的供应商顺序」放到 Redis，秒级生效。

设计约束：
- **settings.py 仍是默认值**：Redis 只存差异（order / allow_fallbacks），
  未命中或 Redis 异常时沿用静态配置，保证可启动、可回滚。
- **读取带进程内缓存**（OVERRIDE_TTL，默认 1s）：避免每请求一次 Redis RTT；
  1s 足以让切换在秒级生效。
- **只覆盖 provider 字段**：不清空其它 extra_body（如 OpenRouter 的 attribution）。

key: cfg:model_override        (hash) field=叶子模型名, value=JSON
     {"order": [...], "allow_fallbacks": bool, "by": str, "at": ISO, "reason": str}
     cfg:model_override:audit  (list) 最近 100 条变更，供回溯
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import time
from typing import Optional

from .redis import rd

logger = logging.getLogger(__name__)

OVERRIDE_TTL = float(os.environ.get("MODEL_OVERRIDE_TTL", "1.0"))
OVERRIDE_KEY = "cfg:model_override"
AUDIT_KEY = "cfg:model_override:audit"
AUDIT_MAX = 100

_cache: dict[str, tuple[float, Optional[dict]]] = {}


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _read_redis(leaf: str) -> Optional[dict]:
    try:
        raw = rd.hget(OVERRIDE_KEY, leaf)
    except Exception as exc:  # Redis 不可用时静默回退静态配置
        logger.warning("读取配置覆盖失败 leaf=%s: %s", leaf, exc)
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("配置覆盖 JSON 非法 leaf=%s: %s", leaf, exc)
        return None
    return payload if isinstance(payload, dict) else None


def get_override(leaf: str, now: Optional[float] = None) -> Optional[dict]:
    """读某叶子的覆盖配置（带 TTL 缓存）。缺失/异常返回 None。"""
    t = now if now is not None else time.time()
    cached = _cache.get(leaf)
    if cached and t - cached[0] < OVERRIDE_TTL:
        return _resolve_schedule(cached[1], t)
    payload = _read_redis(leaf)
    _cache[leaf] = (t, payload)
    return _resolve_schedule(payload, t)


def _pick_slot(schedule: dict, hm: str) -> tuple[Optional[dict], str]:
    """按 HH:MM 选时段槽位；支持跨零点窗口（start > end）。"""
    for window, slot in schedule.items():
        if window == "_default":
            continue
        try:
            start, end = window.split("-")
        except (AttributeError, ValueError):
            continue
        inside = (start <= hm <= end) if start <= end else (hm >= start or hm <= end)
        if inside:
            return (slot if isinstance(slot, dict) else None), str(window)
    default = schedule.get("_default")
    return (default if isinstance(default, dict) else None), "_default"


def _resolve_schedule(payload: Optional[dict], now: Optional[float] = None) -> Optional[dict]:
    """把带 schedule 的覆盖解析成当前时段的实际覆盖（无 schedule 原样返回）。"""
    if not isinstance(payload, dict):
        return None
    schedule = payload.get("schedule")
    if not isinstance(schedule, dict):
        return payload
    t = now if now is not None else time.time()
    hm = time.strftime("%H:%M", time.localtime(t))
    slot, window = _pick_slot(schedule, hm)
    if slot is None:
        return None
    merged = dict(slot)
    for key in ("by", "at", "reason"):
        if key in payload and key not in merged:
            merged[key] = payload[key]
    merged["slot"] = window
    return merged


def get_schedule_weights(alias: str, now: Optional[float] = None) -> dict:
    """读某别名在「当前时段」的叶子权重（用于 choose 的候选打分）。

    schedule 形状：
      {"22:00-08:00": {"weights": {"or/dsv4f": 1.0, "ds/flash": 0.4}},
       "08:00-09:00": {"weights": {...}},
       "_default":    {"weights": {...}}}
    非 schedule 覆盖（仅 order）时返回空 dict，不影响候选打分。
    """
    override = get_override(alias, now)
    weights = (override or {}).get("weights")
    return dict(weights) if isinstance(weights, dict) else {}


def cache_clear() -> None:
    """清空进程内缓存（测试或切换后立即生效用）。"""
    _cache.clear()


def apply_override(cfg: dict) -> dict:
    """把 Redis 覆盖应用到已解析通道的叶子配置，返回新 dict（不修改入参）。

    覆盖点：
    - provider.order：整表替换（同时移除 provider.only，避免与新 order 冲突）
    - provider.allow_fallbacks：若覆盖里显式声明
    """
    leaf = cfg.get("_leaf_model")
    if not leaf:
        return cfg
    override = get_override(leaf)
    if not override:
        return cfg

    order = override.get("order")
    has_af = "allow_fallbacks" in override
    if not order and not has_af:
        return cfg

    out = dict(cfg)
    extra = dict(out.get("extra_body") or {})
    provider = dict(extra.get("provider") or {})
    if order:
        provider["order"] = list(order)
        provider.pop("only", None)
    if has_af:
        provider["allow_fallbacks"] = bool(override["allow_fallbacks"])
    extra["provider"] = provider
    out["extra_body"] = extra
    out["_config_override"] = {
        "leaf": leaf,
        "by": override.get("by"),
        "at": override.get("at"),
        "reason": override.get("reason"),
    }
    return out


def set_override(leaf: str, order: Optional[list[str]] = None, allow_fallbacks: Optional[bool] = None,
                 by: str = "", reason: str = "", schedule: Optional[dict] = None) -> dict:
    """写入覆盖并记审计。

    - 普通覆盖：order / allow_fallbacks 至少提供一个；
    - 时段覆盖：提供 schedule（必须含 `_default` 槽位），每个槽位可带 order / weights。
    """
    if schedule is None and not order and allow_fallbacks is None:
        raise ValueError("order / allow_fallbacks / schedule 至少提供一个")
    if schedule is not None:
        if not isinstance(schedule, dict) or not schedule:
            raise ValueError("schedule 必须是非空 dict")
        if "_default" not in schedule:
            raise ValueError("schedule 必须包含 _default 槽位（无匹配时段时兜底）")
        for window, slot in schedule.items():
            if not isinstance(slot, dict):
                raise ValueError(f"schedule[{window}] 必须是 dict")
        order = None
        allow_fallbacks = None
    payload: dict = {
        "by": by,
        "at": _now_iso(),
        "reason": reason,
    }
    if schedule is not None:
        payload["schedule"] = schedule
    else:
        payload["order"] = list(order) if order else None
    if allow_fallbacks is not None:
        payload["allow_fallbacks"] = bool(allow_fallbacks)
    rd.hset(OVERRIDE_KEY, leaf, json.dumps(payload, ensure_ascii=False))
    _audit({"action": "set", "leaf": leaf, **payload})
    cache_clear()
    return payload


def get_raw_override(leaf: str) -> Optional[dict]:
    """读原始覆盖（不按时段解析），供 CLI 展示 schedule 全貌。"""
    return _read_redis(leaf)


def reset_override(leaf: str, by: str = "", reason: str = "") -> bool:
    """删除覆盖，回退 settings.py 默认值。返回是否确有覆盖被删。"""
    removed = bool(rd.hdel(OVERRIDE_KEY, leaf))
    if removed:
        _audit({"action": "reset", "leaf": leaf, "by": by, "at": _now_iso(), "reason": reason})
    cache_clear()
    return removed


def list_overrides() -> dict[str, dict]:
    """当前所有覆盖（无覆盖返回空 dict）。"""
    try:
        raw = rd.hgetall(OVERRIDE_KEY)
    except Exception as exc:
        logger.warning("列举配置覆盖失败: %s", exc)
        return {}
    out = {}
    for leaf, value in raw.items():
        try:
            out[leaf] = json.loads(value)
        except json.JSONDecodeError:
            out[leaf] = {"invalid": value}
    return out


def audit_log(limit: int = 20) -> list[dict]:
    """最近的变更记录（新→旧）。"""
    try:
        items = rd.lrange(AUDIT_KEY, 0, max(limit, 1) - 1)
    except Exception as exc:
        logger.warning("读取配置审计失败: %s", exc)
        return []
    out = []
    for item in items:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError:
            out.append({"invalid": item})
    return out


def _audit(entry: dict, key: str = AUDIT_KEY) -> None:
    try:
        rd.lpush(key, json.dumps(entry, ensure_ascii=False))
        rd.ltrim(key, 0, AUDIT_MAX - 1)
    except Exception as exc:
        logger.warning("写配置审计失败: %s", exc)


# ── 路由覆盖（PROP-090）：cfg:route ───────────────────────────────────
# value = {"schedule": {slot: [endpoint...]}, "expires_at": epoch?, "by","at","reason"}
# 解析路径每请求读一次，无进程内缓存；TTL 到期自动回退代码默认。
ROUTE_KEY = "cfg:route"
ROUTE_AUDIT_KEY = "cfg:route:audit"


def get_route_override(route: str, now: Optional[float] = None) -> Optional[dict]:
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
    _audit({"action": "route_set", "route": route, **payload}, key=ROUTE_AUDIT_KEY)
    return payload


def reset_route_override(route: str, by: str = "", reason: str = "") -> bool:
    removed = bool(rd.hdel(ROUTE_KEY, route))
    if removed:
        _audit({"action": "route_reset", "route": route, "by": by,
                "at": _now_iso(), "reason": reason}, key=ROUTE_AUDIT_KEY)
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
