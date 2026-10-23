"""Gemini Flash 模型别名、元信息和计价回归测试。"""

import time

import pytest

from gateway.settings import MODEL_ALIASES, MODEL_CONFIGS, _pricing_gemini_flash
from gateway.catalogs import JCHAT_CATALOG


GEMINI_LEAF = "google-csjiangyj/gemini-3.8-flash:high"


def test_gemini_flash_resolves_to_gemini_38_cpa_leaf():
    assert MODEL_ALIASES["gemini-flash"] == "gemini-3.8-flash"
    assert MODEL_ALIASES["gemini-3.8-flash"] == "google/gemini-3.8-flash"
    assert MODEL_ALIASES["google/gemini-3.8-flash"] == "google-csjiangyj/gemini-3.8-flash"
    assert MODEL_ALIASES[GEMINI_LEAF.rsplit(":", 1)[0]] == GEMINI_LEAF


def test_gemini_flash_catalog_metadata():
    config = MODEL_CONFIGS[GEMINI_LEAF]
    assert config["model_name"] == "gemini-3.8-flash-high"
    assert config["protocol"] == "openai-responses"
    assert config["channel"] == "cpa"
    assert config["max_tokens"] == 65536
    assert config["input_modalities"] == ("text", "image")
    assert config["pricing"] is _pricing_gemini_flash


def test_gemini_flash_pricing_tracks_official_rate_period():
    usage = _pricing_gemini_flash(1_000_000, 1_000_000, 100_000)
    introductory = (time.localtime().tm_year, time.localtime().tm_mon, time.localtime().tm_mday) <= (2026, 12, 31)
    input_price, output_price, cache_price = (
        (0.75, 3.75, 0.075) if introductory else (1.50, 7.50, 0.15)
    )
    assert usage["input_usd"] == pytest.approx(input_price * 0.9)
    assert usage["completion_usd"] == pytest.approx(output_price)
    assert usage["cache_read_usd"] == pytest.approx(cache_price * 0.1)


def test_openrouter_gemini_flash_latest_catalog_entry():
    model_id = "gemini-flash-latest:or"
    config = MODEL_CONFIGS[model_id]
    assert model_id in JCHAT_CATALOG["models"]
    assert "flash" not in JCHAT_CATALOG["models"]
    assert "flash:or" not in JCHAT_CATALOG["models"]
    assert config["model_name"] == "~google/gemini-flash-latest"
    assert config["protocol"] == "openai-chat-completions"
    assert config["channel"] == "openrouter"
    assert config["input_modalities"] == ("text", "image")
