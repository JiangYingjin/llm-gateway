"""时段覆盖（schedule）单元测试：槽位选择 / 元信息合并 / 权重读取 / 写入校验。"""

import pytest

from gateway import dynamic_config as dc


def _patch_clock(monkeypatch, hm: str) -> None:
    monkeypatch.setattr(dc.time, "strftime", lambda fmt, t=None: hm)


SCHED = {
    "22:00-08:00": {"order": ["alibaba", "primeintellect"]},
    "08:00-09:00": {"weights": {"or/dsv4f": 0.4, "ds/flash": 1.0}},
    "_default": {"order": ["primeintellect", "alibaba"]},
}


def test_pick_slot_including_overnight():
    assert dc._pick_slot(SCHED, "23:30")[1] == "22:00-08:00"
    assert dc._pick_slot(SCHED, "07:59")[1] == "22:00-08:00"
    assert dc._pick_slot(SCHED, "08:30")[1] == "08:00-09:00"
    assert dc._pick_slot(SCHED, "12:00")[1] == "_default"


def test_resolve_schedule_returns_slot_and_meta(monkeypatch):
    _patch_clock(monkeypatch, "23:30")
    payload = {"schedule": SCHED, "by": "root", "at": "2026-11-19T08:00:00+08:00", "reason": "夜间"}
    out = dc._resolve_schedule(payload)
    assert out["order"] == ["alibaba", "primeintellect"]
    assert out["slot"] == "22:00-08:00"
    assert out["by"] == "root"
    assert out["reason"] == "夜间"


def test_resolve_schedule_passthrough_without_schedule(monkeypatch):
    _patch_clock(monkeypatch, "23:30")
    payload = {"order": ["primeintellect"], "by": "root"}
    assert dc._resolve_schedule(payload) is payload


def test_resolve_schedule_missing_default_returns_none(monkeypatch):
    _patch_clock(monkeypatch, "12:00")
    payload = {"schedule": {"22:00-08:00": {"order": ["alibaba"]}}}
    assert dc._resolve_schedule(payload) is None


def test_get_schedule_weights_reads_current_slot(monkeypatch):
    _patch_clock(monkeypatch, "08:30")
    monkeypatch.setattr(dc, "get_override", lambda alias, now=None: dc._resolve_schedule(
        {"schedule": SCHED}, now))
    assert dc.get_schedule_weights("dsv4f") == {"or/dsv4f": 0.4, "ds/flash": 1.0}
    _patch_clock(monkeypatch, "12:00")
    assert dc.get_schedule_weights("dsv4f") == {}


def test_set_override_requires_default_slot(monkeypatch):
    with pytest.raises(ValueError):
        dc.set_override("dsv4f", schedule={"22:00-08:00": {"order": ["alibaba"]}}, by="t")


def test_set_override_rejects_non_dict_slot(monkeypatch):
    with pytest.raises(ValueError):
        dc.set_override("dsv4f", schedule={"_default": "oops"}, by="t")


def test_set_override_writes_schedule(monkeypatch):
    calls = {}
    monkeypatch.setattr(dc.rd, "hset", lambda k, f, v: calls.setdefault("hset", (k, f, v)))
    monkeypatch.setattr(dc, "_audit", lambda item: calls.setdefault("audit", item))
    payload = dc.set_override("dsv4f", schedule=SCHED, by="t", reason="测试")
    assert payload["schedule"] == SCHED
    assert calls["hset"][0] == dc.OVERRIDE_KEY
    assert calls["audit"]["action"] == "set"
