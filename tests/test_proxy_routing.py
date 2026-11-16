"""出口策略：国产模型直连、其余走 mihomo（2026-11-16）。"""
import pytest

from gateway import settings
from gateway.settings import MODEL_CONFIGS, model_proxy
from gateway.providers.channel import resolve_channel


@pytest.mark.parametrize("name", [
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
])
def test_cn_org_models_go_direct(name):
    assert model_proxy(name, default=None) == ""


@pytest.mark.parametrize("name", [
    "google/gemini-3-flash-preview",
    "google/gemini-2.5-flash-lite",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6-luna",
    "meta/muse-spark-1.2-contributor",
    "mistralai/mistral-large",
])
def test_region_restricted_models_keep_proxy(name):
    assert model_proxy(name, default=None) is None


def test_names_without_org_prefix_keep_default():
    # 方舟等通道用裸模型名，不该被误判成国产直连
    assert model_proxy("deepseek-v4-flash", default=None) is None


def test_default_is_returned_for_non_cn(monkeypatch):
    monkeypatch.setattr(settings, "LLM_DIRECT_CN_MODELS", False)
    assert settings.model_proxy("deepseek/deepseek-v4.1-flash-1017", default="http://p") == "http://p"


def test_openrouter_leaf_configs_wired():
    assert MODEL_CONFIGS["or/dsv4f"]["proxy"] == ""
    assert MODEL_CONFIGS["dsv4f:max"]["proxy"] == ""
    assert MODEL_CONFIGS["glm53f"]["proxy"] == ""
    assert MODEL_CONFIGS["qwen38f"]["proxy"] == ""
    assert MODEL_CONFIGS["ling"]["proxy"] == ""
    # 地区受限模型保持走代理（None = 走 mihomo）
    assert not MODEL_CONFIGS["or/gemini-flash-latest"]["proxy"]
    assert not MODEL_CONFIGS["haiku"]["proxy"]


def test_resolve_channel_keeps_leaf_proxy():
    # openrouter 通道自身不带 proxy，叶子显式值必须保留（否则上面的接线会被覆盖）
    resolved = resolve_channel({"channel": "openrouter", "model_name": "x", "proxy": ""})
    assert resolved["proxy"] == ""

    resolved = resolve_channel({"channel": "openrouter", "model_name": "x", "proxy": "http://p"})
    assert resolved["proxy"] == "http://p"
