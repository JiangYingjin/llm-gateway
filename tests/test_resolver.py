"""PROP-090 resolver：有序计划、投影、变体、provider 固定、健康与覆盖。"""
import time

import pytest

from gateway import resolver
from gateway import upstream_health as uh
from gateway.settings import MODEL_CONFIGS


@pytest.fixture(autouse=True)
def _healthy(monkeypatch):
    monkeypatch.setattr(uh, "is_endpoint_healthy", lambda *a, **k: True)
    monkeypatch.setattr(resolver.dyn, "get_route_schedule", lambda *a, **k: None)


def _at(hhmm: str) -> float:
    hh, mm = hhmm.split(":")
    now = time.localtime()
    return time.mktime((now.tm_year, now.tm_mon, now.tm_mday, int(hh), int(mm), 0, 0, 0, -1))


def test_dsf_order_follows_time_window():
    day = resolver.resolve("dsf", now=_at("12:00"))
    night = resolver.resolve("dsf", now=_at("23:00"))
    # 白天 Alibaba 峰时价翻倍 → 退到 DI/pearl 之后；夜间谷价 → 回到第 2。PI 恒排末位。
    assert [c["_leaf_model"] for c in day] == [
        "or-ant/dsf", "or-di/dsf", "or-pearl/dsf", "or-ali/dsf", "ds/flash", "or-pi/dsf",
    ]
    assert [c["_leaf_model"] for c in night] == [
        "or-ant/dsf", "or-ali/dsf", "or-di/dsf", "or-pearl/dsf", "ds/flash", "or-pi/dsf",
    ]


def test_or_view_is_projection_of_dsf():
    day = resolver.resolve("or/dsf", now=_at("12:00"))
    night = resolver.resolve("or/dsf", now=_at("23:00"))
    assert [c["_leaf_model"] for c in day] == [
        "or-ant/dsf", "or-di/dsf", "or-pearl/dsf", "or-ali/dsf", "or-pi/dsf",
    ]
    assert [c["_leaf_model"] for c in night] == [
        "or-ant/dsf", "or-ali/dsf", "or-di/dsf", "or-pearl/dsf", "or-pi/dsf",
    ]


def test_variant_is_overlay_not_a_node():
    plan = resolver.resolve("luna:max", now=_at("12:00"))
    assert plan[0]["_leaf_model"] == "codex-jyjcx/luna"
    assert plan[0]["reasoning"] == {"effort": "max"}
    # 兼容视图仍可查到旧名字
    assert MODEL_CONFIGS["luna:max"]["candidates"] == ["codex-jyjcx/luna", "or/luna"]


def test_provider_endpoint_pins_only():
    plan = resolver.resolve("or-ali/dsf", now=_at("12:00"))
    assert len(plan) == 1
    cfg = plan[0]
    assert cfg["_leaf_model"] == "or-ali/dsf"
    assert cfg["max_tokens"] == 393216
    assert cfg["extra_body"]["provider"] == {"only": ["alibaba"], "allow_fallbacks": False}


def test_health_skips_only_the_cooling_endpoint(monkeypatch):
    monkeypatch.setattr(
        uh, "is_endpoint_healthy",
        lambda ep, *a, **k: ep != "or-pi/dsf",
    )
    plan = resolver.resolve("dsf", now=_at("12:00"))
    assert [c["_leaf_model"] for c in plan] == [
        "or-ant/dsf", "or-di/dsf", "or-pearl/dsf", "or-ali/dsf", "ds/flash",
    ]


def test_route_override_reorders(monkeypatch):
    monkeypatch.setattr(
        resolver.dyn, "get_route_schedule",
        lambda route, now=None: (
            {"_default": ["ds/flash", "or-pi/dsf"]} if route == "dsf" else None
        ),
    )
    plan = resolver.resolve("dsf", now=_at("12:00"))
    assert [c["_leaf_model"] for c in plan][:2] == ["ds/flash", "or-pi/dsf"]
    # 投影跟随覆盖
    projected = resolver.resolve("or/dsf", now=_at("12:00"))
    assert [c["_leaf_model"] for c in projected] == ["or-pi/dsf"]


def test_aliases_and_variants():
    assert resolver.resolve("ds/f", now=_at("12:00"))[0]["_leaf_model"] == "ds/flash"
    assert resolver.resolve("flash:or", now=_at("12:00"))[0]["_leaf_model"] == "or/flash"
    assert resolver.resolve("dsv4f:none", now=_at("12:00"))[0]["reasoning"] == {"effort": "none"}


def test_unknown_model_raises():
    with pytest.raises(resolver.UnknownModel):
        resolver.resolve("no/such-model")
