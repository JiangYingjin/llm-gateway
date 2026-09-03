"""配置 schema 校验（PROP-083 P6）：启动时捕获 MODEL_CONFIGS/CHANNELS 结构错误。

宽松校验：只查明显错误（未知 protocol / channel / candidates 不是叶子模型 / 配置非 dict）。
不阻塞启动（logging.warning 告警），供部署预校验与启动期发现配置漂移。
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# 协议名集合（避免 import providers 引发循环，用字面集合；与 providers/registry.PROTOCOL_CLASSES 同步）
_KNOWN_PROTOCOLS = {"openai-chat", "openai-chat-completions", "gemini", "openai-responses"}


def validate_model_configs(model_configs: dict, channels: dict) -> list:
    """校验模型配置与通道，返回错误列表（空 = 通过）。"""
    errors = []
    for name, cfg in model_configs.items():
        if not isinstance(cfg, dict):
            errors.append(f"模型 {name}: 配置非 dict")
            continue
        proto = cfg.get("protocol") or cfg.get("provider")
        if proto and proto not in _KNOWN_PROTOCOLS:
            errors.append(f"模型 {name}: 未知 protocol/provider {proto}")
        if "candidates" in cfg:
            candidates = cfg["candidates"]
            if not isinstance(candidates, list) or not candidates:
                errors.append(f"模型 {name}: candidates 应为非空 list")
                continue
            for leaf in candidates:
                leaf_cfg = model_configs.get(leaf)
                if not isinstance(leaf_cfg, dict) or "candidates" in leaf_cfg or not leaf_cfg.get("channel"):
                    errors.append(f"模型 {name}: 候选叶子 {leaf} 无效")
        else:
            ch = cfg.get("channel")
            if isinstance(ch, str) and ch not in channels:
                errors.append(f"模型 {name}: channel {ch} 不在 CHANNELS")
    for uid, ch in channels.items():
        if not hasattr(ch, "base_url") or not hasattr(ch, "api_key"):
            errors.append(f"通道 {uid}: 缺 base_url/api_key")
    return errors


def run_validation(model_configs: Optional[dict] = None, channels: Optional[dict] = None) -> list:
    """执行校验并记录告警。返回错误列表。"""
    from .settings import MODEL_CONFIGS
    from .providers.channel import CHANNELS
    mc = model_configs if model_configs is not None else MODEL_CONFIGS
    ch = channels if channels is not None else CHANNELS
    errors = validate_model_configs(mc, ch)
    if errors:
        for e in errors:
            logger.warning("[config-validation] %s", e)
    return errors
