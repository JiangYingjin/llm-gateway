"""会话亲和（PROP-020）：同一会话尽量固定同一上游，复用上游前缀缓存。

Redis 存储（key: aff:<model>:<affinity_key> → upstream_id，TTL 可配），
跨蓝绿双实例共享；冷却/故障时允许打破亲和（由 chat.py 路由逻辑更新）。
"""

from __future__ import annotations

import hashlib
import json
import logging

from .redis import rd
from .settings import AFFINITY_ENABLED, AFFINITY_TTL, AFFINITY_CACHE_PREFIX

logger = logging.getLogger(__name__)

_PREFIX = AFFINITY_CACHE_PREFIX + ":"


def _key(model: str, affinity_key: str) -> str:
    return f"{_PREFIX}{model}:{affinity_key}"


def get(model: str, affinity_key: str) -> str | None:
    if not AFFINITY_ENABLED:
        return None
    try:
        return rd.get(_key(model, affinity_key))
    except Exception:
        return None


def set(model: str, affinity_key: str, upstream_id: str, ttl: int | None = None) -> None:
    if not AFFINITY_ENABLED:
        return
    try:
        rd.setex(_key(model, affinity_key), ttl or AFFINITY_TTL, upstream_id)
    except Exception as e:
        logger.warning("affinity.set 失败: %s", e)


def clear(model: str, affinity_key: str) -> None:
    if not AFFINITY_ENABLED:
        return
    try:
        rd.delete(_key(model, affinity_key))
    except Exception:
        pass


def weak_affinity_key(messages: list) -> str | None:
    """无显式会话时的弱亲和键：首条 user 消息的稳定哈希（与 Gemini thought_sig 同源）。"""
    if not messages:
        return None
    first_user = next((m for m in messages if m.get("role") == "user"), None)
    if not first_user:
        return None
    _c = first_user.get("content") or ""
    _raw = _c if isinstance(_c, str) else json.dumps(_c, sort_keys=True)
    return f"msg_{hashlib.md5(_raw.encode()).hexdigest()[:8]}"
