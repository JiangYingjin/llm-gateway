import pytest

from gateway.config_validation import run_validation, validate_model_configs
from gateway.providers.channel import Channel


def _channel(**kwargs):
    values = {"base_url": "https://example.test", "api_key": "key"}
    values.update(kwargs)
    return Channel(**values)


def test_current_configuration_passes_semantic_validation():
    assert run_validation() == []


def test_unknown_channel_and_protocol_are_reported():
    errors = validate_model_configs(
        {"m": {"protocol": "not-a-protocol", "channel": "missing"}},
        {"known": _channel()},
    )
    assert any("channel missing" in error for error in errors)
    assert any("未知 protocol/provider" in error for error in errors)


def test_route_must_reference_leaf_models():
    errors = validate_model_configs(
        {"route": {"candidates": ["missing", "nested"]}, "nested": {"candidates": ["x"]}},
        {},
    )
    assert any("候选叶子 missing 无效" in error for error in errors)
    assert any("候选叶子 nested 无效" in error for error in errors)


def test_oauth_transport_combination_is_semantically_checked():
    errors = validate_model_configs(
        {"m": {"protocol": "openai-responses", "channel": "codex"}},
        {"codex": _channel(provider="openai-responses", oauth_provider="openai-codex", transport="sse")},
    )
    assert any("OAuth 通道 transport 应为 websocket 或 auto" in error for error in errors)


def test_strict_mode_raises_but_non_strict_mode_collects():
    configs = {"m": {"protocol": "openai-responses", "channel": "missing"}}
    assert run_validation(configs, {}, strict=False)
    with pytest.raises(ValueError, match="配置校验失败"):
        run_validation(configs, {}, strict=True)


def test_external_upstream_failure_is_not_a_schema_error():
    errors = validate_model_configs(
        {"m": {"protocol": "openai-responses", "channel": "upstream"}},
        {"upstream": _channel(
            base_url="https://temporarily-unreachable.invalid",
            provider="openai-responses",
        )},
    )
    assert errors == []
