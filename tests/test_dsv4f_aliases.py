"""DeepSeek Flash 短名别名需保持路由与公共模型目录一致。"""

import asyncio
import json

import pytest

from gateway import list_models
from gateway.router import ModelRouter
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
        ("or/dsf", "or/dsv4f"),
        ("ark/dsf", "ark/dsv4f"),
        ("ark-jiangyj/dsf", "ark-jiangyj/dsv4f"),
        ("ark-feishu/dsf", "ark-feishu/dsv4f"),
        ("ark-doubao/dsf", "ark-doubao/dsv4f"),
        ("oc/dsf", "oc/dsv4f"),
    ],
)
def test_namespaced_dsf_aliases_resolve_to_expected_targets(alias, target):
    assert MODEL_ALIASES[alias] == target
    assert resolve_alias(alias) == target


def test_kilo_alias_chains_through_dsf_to_dsv4f():
    assert MODEL_ALIASES["kilo"] == "dsf"
    assert MODEL_ALIASES["dsf"] == "dsv4f"
    assert resolve_alias("kilo") == "dsv4f"


@pytest.mark.parametrize(
    ("alias", "target", "channel"),
    [
        ("or/dsf", "or/dsv4f", "openrouter"),
        ("ark-jiangyj/dsf", "ark-jiangyj/dsv4f", "ark-jiangyj"),
        ("ark-feishu/dsf", "ark-feishu/dsv4f", "ark-feishu"),
        ("ark-doubao/dsf", "ark-doubao/dsv4f", "ark-doubao"),
    ],
)
def test_namespaced_alias_routes_to_the_same_leaf(alias, target, channel):
    _, config, _, _, _ = route(alias)

    assert config["_leaf_model"] == target
    assert config["channel"] == channel
    assert config["pricing"] is MODEL_CONFIGS[target]["pricing"]


def test_ark_route_alias_keeps_the_ark_only_candidate_set():
    _, config, _, _, _ = route("ark/dsf")

    assert config["candidates"] == MODEL_CONFIGS["ark/dsv4f"]["candidates"]
    assert config["_leaf_model"] in config["candidates"]


def test_v1_models_lists_short_aliases_with_target_metadata():
    response = asyncio.run(list_models(None))
    data = json.loads(response.body)["data"]
    entries = {item["id"]: item for item in data}

    aliases = (
        "dsf",
        "kilo",
        "or/dsf",
        "ark/dsf",
        "ark-jiangyj/dsf",
        "ark-feishu/dsf",
        "ark-doubao/dsf",
        "oc/dsf",
    )
    assert set(aliases) <= entries.keys()

    for alias, target in (
        ("dsf", "dsv4f"),
        ("kilo", "dsv4f"),
        ("or/dsf", "or/dsv4f"),
        ("ark/dsf", "ark/dsv4f"),
        ("ark-jiangyj/dsf", "ark-jiangyj/dsv4f"),
        ("ark-feishu/dsf", "ark-feishu/dsv4f"),
        ("ark-doubao/dsf", "ark-doubao/dsv4f"),
    ):
        alias_entry = {**entries[alias], "id": entries[target]["id"]}
        assert alias_entry == entries[target]
