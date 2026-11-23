"""DeepSeek Flash 短名别名需保持路由与公共模型目录一致。"""

import asyncio
import json

import pytest

from gateway import list_models
from gateway.router import ModelRouter, resolve_and_merge
from gateway.settings import MODEL_ALIASES, MODEL_CONFIGS, resolve_alias


def route(model: str):
    return ModelRouter(
        model,
        msgs=[{"role": "user", "content": "hi"}],
        tools=[],
        tool_choice="auto",
        prompt="",
        params={},
        affinity_key=lambda: None,
    ).route()


@pytest.mark.parametrize(
    ("alias", "target"),
    [
        ("or/dsv4f", "or/dsf"),
        # 2026-11-19 全量停用 ark / oc：ark-*/dsf 与 oc/dsf 别名一并移除。
    ],
)
def test_namespaced_dsf_aliases_resolve_to_expected_targets(alias, target):
    assert MODEL_ALIASES[alias] == target
    assert resolve_alias(alias) == target


def test_main_alias_chains_through_dsf():
    assert MODEL_ALIASES["main"] == "dsf"
    assert MODEL_ALIASES["dsv4f"] == "dsf"
    assert resolve_alias("main") == "dsf"


@pytest.mark.parametrize(
    ("alias", "channel"),
    [
        ("or/dsv4f", "openrouter"),
        # 2026-11-19 全量停用 ark / oc：对应别名不再注册。
    ],
)
def test_namespaced_alias_routes_to_the_same_leaf(alias, channel):
    _, config, _, _, _ = route(alias)

    assert config["_leaf_model"] in (
        "or-ant/dsf", "or-pearl/dsf", "or-di/dsf", "or-ali/dsf", "or-pi/dsf",
    )
    assert config["channel"] == channel
    assert config["pricing"] is MODEL_CONFIGS[config["_leaf_model"]]["pricing"]


def test_v1_models_lists_short_aliases_with_target_metadata():
    response = asyncio.run(list_models(None))
    data = json.loads(response.body)["data"]
    entries = {item["id"]: item for item in data}

    aliases = (
        "dsf",
        "main",
        "or/dsf",
    )
    assert set(aliases) <= entries.keys()

    for alias, target in (
        ("dsf", "dsv4f"),
        ("main", "dsv4f"),
        ("or/dsf", "or/dsv4f"),
    ):
        alias_entry = {**entries[alias], "id": entries[target]["id"]}
        assert alias_entry == entries[target]


def test_provider_endpoint_pins_only_and_uses_endpoint_cap():
    """provider 端点硬钉 only；max_tokens 由端点能力决定，不再有路由级 min 合并。"""
    alias_cfg = {**MODEL_CONFIGS["dsv4f"], "candidates": ["or-pi/dsf"]}

    merged, _ = resolve_and_merge(alias_cfg, lambda: None)

    assert merged["_leaf_model"] == "or-pi/dsf"
    assert merged["max_tokens"] == MODEL_CONFIGS["or-pi/dsf"]["max_tokens"] == 131072
    assert merged["extra_body"]["provider"] == {
        "only": ["primeintellect"], "allow_fallbacks": False,
    }


def test_or_view_projects_dsf_openrouter_endpoints():
    """or/dsf 是 dsf 的投影：只保留 OpenRouter 端点，顺序不变。"""
    assert MODEL_CONFIGS["or/dsf"]["candidates"] == [
        "or-ant/dsf", "or-ali/dsf", "or-pi/dsf", "or-di/dsf", "or-pearl/dsf",
    ]
