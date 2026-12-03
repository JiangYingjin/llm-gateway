"""出口策略：OpenRouter 默认一律走 mihomo 代理；直连仅作可选的对照实验（2026-11-16）。"""
import pytest

from gateway import settings
from gateway.settings import CLASH_PROXY_URL, MODEL_CONFIGS, model_proxy
from gateway.providers.channel import resolve_channel

CN_MODELS = [
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.8-flash",
    "qwen/qwen3-coder-next",
    "z-ai/glm-5.3-flash",
    "moonshotai/kimi-k2.5",
    "minimax/minimax-m3.1-flash",
    "inclusionai/ling-3.0-flash",
    "stepfun/step-3.7-flash",
    "xiaomi/mimo-v2.6-flash",
]


@pytest.mark.parametrize("name", CN_MODELS)
def test_default_routes_everything_through_proxy(name):
    assert model_proxy(name) == CLASH_PROXY_URL


@pytest.mark.parametrize("name", [
    "google/gemini-3-flash-preview",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6-luna",
    "meta/muse-spark-1.2-contributor",
])
def test_region_restricted_models_use_proxy(name):
    assert model_proxy(name) == CLASH_PROXY_URL


def test_direct_experiment_switch(monkeypatch):
    """LLM_DIRECT_CN_MODELS=1 时国产厂商直连，其余仍走代理。"""
    monkeypatch.setattr(settings, "LLM_DIRECT_CN_MODELS", True)

    assert settings.model_proxy("deepseek/deepseek-v4.1-flash-1017") == ""
    assert settings.model_proxy("qwen/qwen3.8-flash") == ""
    assert settings.model_proxy("google/gemini-3-flash-preview") == CLASH_PROXY_URL


def test_names_without_org_prefix_use_default():
    # 方舟等通道用裸模型名，不该被误判
    assert model_proxy("deepseek-v4-flash") == CLASH_PROXY_URL


def test_openrouter_leaf_configs_wired_to_proxy():
    for key in ("or-pi/dsf", "or-pareto/dsf", "or-ali/dsf", "glm53f", "qwen38f", "ling",
                "or/luna", "or/gemini-flash-latest", "haiku"):
        assert MODEL_CONFIGS[key]["proxy"] == CLASH_PROXY_URL, key


def test_non_openrouter_channels_untouched():
    # DeepSeek 官方通道的 leaf 不写 proxy，由通道定义决定（proxy="" 直连）
    assert "proxy" not in MODEL_CONFIGS["ds/flash"]
    resolved = resolve_channel(dict(MODEL_CONFIGS["ds/flash"]))
    assert resolved["proxy"] == ""


def test_resolve_channel_keeps_leaf_proxy():
    resolved = resolve_channel({"channel": "openrouter", "model_name": "x", "proxy": ""})
    assert resolved["proxy"] == ""

    resolved = resolve_channel({"channel": "openrouter", "model_name": "x", "proxy": "http://p"})
    assert resolved["proxy"] == "http://p"
