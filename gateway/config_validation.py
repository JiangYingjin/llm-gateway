"""MODEL_CONFIGS / CHANNELS 的静态与语义校验（PROP-083 P6）。

校验分成两层：静态结构（类型、候选引用、通道字段和枚举值）与语义一致性
（模型协议与通道协议、OAuth 与 Responses/WS 传输的组合）。这里不检查外部
上游是否可达；上游故障属于运行时健康状态，不应在启动时被误判成配置错误。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from numbers import Real
from typing import Any, Optional

logger = logging.getLogger(__name__)

# 与 providers/registry.PROTOCOL_CLASSES 保持同步，但不直接 import，避免启动期循环依赖。
_KNOWN_PROTOCOLS = {
    "openai-chat",
    "openai-chat-completions",
    "gemini",
    "gemini-internal",
    "openai-responses",
    "openai-images",
}
_PROTOCOL_FAMILY = {
    "openai-chat": "openai-chat",
    "openai-chat-completions": "openai-chat",
    "gemini": "gemini",
    "openai-responses": "openai-responses",
    "openai-images": "openai-images",
}
_KNOWN_TRANSPORTS = {"sse", "websocket", "auto"}
_DEFAULT_PROTOCOL = "openai-chat-completions"


def _value(obj: Any, key: str, default: Any = None) -> Any:
    """同时读取 Channel 对象和测试/配置中的 dict。"""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _protocol_error(name: str, protocol: Any) -> str | None:
    if protocol is not None and protocol not in _KNOWN_PROTOCOLS:
        return f"模型 {name}: 未知 protocol/provider {protocol}"
    return None


def _validate_transport_fields(owner: str, cfg: Any) -> list[str]:
    errors: list[str] = []
    transport = _value(cfg, "transport")
    if transport is not None:
        if not isinstance(transport, str) or transport not in _KNOWN_TRANSPORTS:
            errors.append(f"{owner}: transport 应为 sse/websocket/auto，实际为 {transport!r}")

    for field in ("ttft_timeout", "ws_idle_timeout"):
        value = _value(cfg, field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or value < 0
        ):
            errors.append(f"{owner}: {field} 应为非负数字，实际为 {value!r}")
    for field in ("ttft_retries", "sse_connect_retries"):
        value = _value(cfg, field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            errors.append(f"{owner}: {field} 应为非负整数，实际为 {value!r}")

    path = _value(cfg, "path")
    if path is not None and (not isinstance(path, str) or not path.startswith("/")):
        errors.append(f"{owner}: path 应为以 / 开头的字符串，实际为 {path!r}")

    images_path = _value(cfg, "images_path")
    if images_path is not None and (
        not isinstance(images_path, str) or not images_path.startswith("/")
    ):
        errors.append(f"{owner}: images_path 应为以 / 开头的字符串，实际为 {images_path!r}")
    images_timeout = _value(cfg, "images_timeout")
    if images_timeout is not None and (
        isinstance(images_timeout, bool)
        or not isinstance(images_timeout, Real)
        or images_timeout <= 0
    ):
        errors.append(f"{owner}: images_timeout 应为正数，实际为 {images_timeout!r}")

    oauth = _value(cfg, "oauth_provider")
    if oauth is not None and not isinstance(oauth, str):
        errors.append(f"{owner}: oauth_provider 应为字符串，实际为 {oauth!r}")
    credential_path = _value(cfg, "credential_path")
    if credential_path is not None and not isinstance(credential_path, str):
        errors.append(f"{owner}: credential_path 应为字符串")
    use_zstd = _value(cfg, "use_zstd")
    if use_zstd is not None and not isinstance(use_zstd, bool):
        errors.append(f"{owner}: use_zstd 应为 bool，实际为 {use_zstd!r}")
    return errors


def _validate_channel(owner: str, channel: Any) -> list[str]:
    errors: list[str] = []
    if channel is None:
        return [f"{owner}: 通道不存在"]

    base_url = _value(channel, "base_url")
    api_key = _value(channel, "api_key")
    if base_url is None or not isinstance(base_url, str):
        errors.append(f"通道 {owner}: 缺少 string 类型 base_url")
    if api_key is None or not isinstance(api_key, str):
        errors.append(f"通道 {owner}: 缺少 string 类型 api_key")

    provider = _value(channel, "provider")
    if provider is not None and provider not in _KNOWN_PROTOCOLS:
        errors.append(f"通道 {owner}: 未知 provider {provider}")

    protocols = _value(channel, "protocols")
    if protocols is not None:
        if not isinstance(protocols, list) or not protocols:
            errors.append(f"通道 {owner}: protocols 应为非空 list")
        else:
            for protocol in protocols:
                if protocol not in _KNOWN_PROTOCOLS:
                    errors.append(f"通道 {owner}: protocols 含未知协议 {protocol!r}")

    errors.extend(_validate_transport_fields(f"通道 {owner}", channel))
    oauth = _value(channel, "oauth_provider")
    if oauth is not None:
        if provider != "openai-responses":
            errors.append(f"通道 {owner}: oauth_provider 只能用于 openai-responses")
        if _value(channel, "transport") not in {"websocket", "auto"}:
            errors.append(f"通道 {owner}: OAuth 通道 transport 应为 websocket 或 auto")
    return errors


def _channel_for_model(name: str, cfg: Mapping, channels: Mapping) -> tuple[Any, list[str]]:
    """解析模型的通道引用，返回（通道对象/内联 dict，错误）。"""
    channel = cfg.get("channel")
    if isinstance(channel, str):
        if channel not in channels:
            return None, [f"模型 {name}: channel {channel} 不在 CHANNELS"]
        return channels[channel], []
    if isinstance(channel, Mapping):
        return channel, []
    if "base_url" in cfg and "api_key" in cfg:
        return cfg, []
    return None, [f"模型 {name}: 叶子模型缺少 channel 或 base_url/api_key"]


def validate_model_configs(model_configs: dict, channels: dict) -> list[str]:
    """校验模型路由、通道和协议组合，返回错误列表（空 = 通过）。"""
    errors: list[str] = []
    if not isinstance(model_configs, Mapping):
        return ["MODEL_CONFIGS 应为 dict"]
    if not isinstance(channels, Mapping):
        return ["CHANNELS 应为 dict"]

    for uid, channel in channels.items():
        errors.extend(_validate_channel(str(uid), channel))

    for name, cfg in model_configs.items():
        if not isinstance(cfg, Mapping):
            errors.append(f"模型 {name}: 配置非 dict")
            continue

        candidates = cfg.get("candidates")
        if "candidates" in cfg:
            if not isinstance(candidates, list) or not candidates:
                errors.append(f"模型 {name}: candidates 应为非空 list")
                continue
            for leaf in candidates:
                if not isinstance(leaf, str):
                    errors.append(f"模型 {name}: 候选模型名应为字符串，实际为 {leaf!r}")
                    continue
                leaf_cfg = model_configs.get(leaf)
                if not isinstance(leaf_cfg, Mapping) or "candidates" in leaf_cfg:
                    errors.append(f"模型 {name}: 候选叶子 {leaf} 无效")
            # 路由模型本身没有物理通道，但仍可携带协议元数据，校验其枚举。
            protocol = cfg.get("protocol") or cfg.get("provider")
            if protocol is not None and protocol not in _KNOWN_PROTOCOLS:
                errors.append(f"模型 {name}: 未知 protocol/provider {protocol}")
            errors.extend(_validate_transport_fields(f"模型 {name}", cfg))
            continue

        channel, channel_errors = _channel_for_model(str(name), cfg, channels)
        errors.extend(channel_errors)
        errors.extend(_validate_transport_fields(f"模型 {name}", cfg))

        explicit_protocol = cfg.get("protocol") or cfg.get("provider")
        channel_protocol = _value(channel, "provider") if channel is not None else None
        channel_protocols = (_value(channel, "protocols") or []) if channel is not None else []
        effective_protocol = explicit_protocol or channel_protocol or _DEFAULT_PROTOCOL
        if effective_protocol not in _KNOWN_PROTOCOLS:
            errors.append(f"模型 {name}: 未知 protocol/provider {effective_protocol}")
        if explicit_protocol and channel_protocol and explicit_protocol not in channel_protocols:
            explicit_family = _PROTOCOL_FAMILY.get(explicit_protocol)
            channel_family = _PROTOCOL_FAMILY.get(channel_protocol)
            if explicit_family and channel_family and explicit_family != channel_family:
                errors.append(
                    f"模型 {name}: protocol {explicit_protocol} 与通道 provider {channel_protocol} 不一致"
                )

        # 内联通道不在 CHANNELS 循环中，需要在此处补做通道字段校验；命名通道只校验一次。
        if isinstance(cfg.get("channel"), Mapping) or (
            "channel" not in cfg and "base_url" in cfg and "api_key" in cfg
        ):
            errors.extend(_validate_channel(f"模型 {name}", channel))

    return errors


def run_validation(
    model_configs: Optional[dict] = None,
    channels: Optional[dict] = None,
    *,
    strict: bool = False,
) -> list[str]:
    """执行校验并记录结果；strict 模式在确定性配置错误上阻止启动。"""
    from .settings import MODEL_CONFIGS
    from .providers.channel import CHANNELS

    mc = model_configs if model_configs is not None else MODEL_CONFIGS
    ch = channels if channels is not None else CHANNELS
    errors = validate_model_configs(mc, ch)
    if errors:
        log = logger.error if strict else logger.warning
        for error in errors:
            log("[config-validation] %s", error)
        if strict:
            raise ValueError("配置校验失败:\n- " + "\n- ".join(errors))
    return errors
