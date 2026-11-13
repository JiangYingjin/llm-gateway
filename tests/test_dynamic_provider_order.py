"""运行时上游顺序覆盖层（gateway/dynamic_config.py）的单元测试。

覆盖四个契约：
1. 无覆盖 → 原样返回（不拷贝、不改动）
2. 有覆盖 → 只替换 provider.order / allow_fallbacks，保留其它 extra_body
3. TTL 缓存减少 Redis 读；切换后 cache_clear 立即生效
4. Redis 异常 → 回退静态配置，不影响请求
以及 resolve_and_merge 集成路径。
"""

from __future__ import annotations

import pytest

from gateway import dynamic_config as dc


class FakeRedis:
    def __init__(self, fail: bool = False):
        self.h: dict[str, str] = {}
        self.l: list[str] = []
        self.fail = fail

    def _guard(self):
        if self.fail:
            raise RuntimeError("redis down")

    def hget(self, key, field):
        self._guard()
        return self.h.get(field)

    def hset(self, key, field, value):
        self._guard()
        self.h[field] = value

    def hdel(self, key, field):
        self._guard()
        return 1 if self.h.pop(field, None) is not None else 0

    def hgetall(self, key):
        self._guard()
        return dict(self.h)

    def lpush(self, key, value):
        self._guard()
        self.l.insert(0, value)

    def ltrim(self, key, start, end):
        pass

    def lrange(self, key, start, end):
        self._guard()
        return self.l[start:end + 1]


@pytest.fixture(autouse=True)
def _clear_cache():
    dc.cache_clear()
    yield
    dc.cache_clear()


def test_no_override_returns_same_object(monkeypatch):
    monkeypatch.setattr(dc, "rd", FakeRedis())
    cfg = {"_leaf_model": "or/dsv4f", "extra_body": {"provider": {"order": ["a"]}}}
    assert dc.apply_override(cfg) is cfg


def test_leaf_without_name_is_untouched(monkeypatch):
    monkeypatch.setattr(dc, "rd", FakeRedis())
    cfg = {"extra_body": {"provider": {"order": ["a"]}}}
    assert dc.apply_override(cfg) is cfg


def test_override_replaces_order_and_preserves_other_fields(monkeypatch):
    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    dc.set_override("or/dsv4f", ["deepseek", "alibaba"], by="tester", reason="PI 429")

    cfg = {
        "_leaf_model": "or/dsv4f",
        "extra_body": {"provider": {"order": ["old"], "only": ["x"]}, "app": "gw"},
    }
    out = dc.apply_override(cfg)

    assert out["extra_body"]["provider"]["order"] == ["deepseek", "alibaba"]
    assert "only" not in out["extra_body"]["provider"]
    assert out["extra_body"]["app"] == "gw"
    assert out["_config_override"]["by"] == "tester"
    # 入参不被修改
    assert cfg["extra_body"]["provider"]["order"] == ["old"]


def test_allow_fallbacks_override(monkeypatch):
    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    dc.set_override("or/dsv4f", None, allow_fallbacks=True, by="tester")

    out = dc.apply_override({"_leaf_model": "or/dsv4f", "extra_body": {"provider": {"order": ["a"]}}})
    assert out["extra_body"]["provider"]["allow_fallbacks"] is True
    assert out["extra_body"]["provider"]["order"] == ["a"]


def test_ttl_cache_keeps_value_within_window(monkeypatch):
    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    dc.set_override("or/dsv4f", ["deepseek"], by="t")
    dc.cache_clear()

    dc.get_override("or/dsv4f", now=100.0)
    # 绕过 set_override 直接改底层，TTL 内不应看到新值
    rd.h["or/dsv4f"] = '{"order": ["together"]}'
    assert dc.get_override("or/dsv4f", now=100.5)["order"] == ["deepseek"]
    assert dc.get_override("or/dsv4f", now=102.0)["order"] == ["together"]


def test_redis_failure_falls_back(monkeypatch):
    monkeypatch.setattr(dc, "rd", FakeRedis(fail=True))
    cfg = {"_leaf_model": "or/dsv4f", "extra_body": {"provider": {"order": ["a"]}}}
    assert dc.apply_override(cfg) is cfg


def test_reset_removes_override(monkeypatch):
    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    dc.set_override("or/dsv4f", ["deepseek"], by="t")
    assert dc.reset_override("or/dsv4f", by="t") is True
    assert dc.apply_override({"_leaf_model": "or/dsv4f"}) == {"_leaf_model": "or/dsv4f"}
    assert dc.reset_override("or/dsv4f") is False


def test_audit_records_changes(monkeypatch):
    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    dc.set_override("or/dsv4f", ["deepseek"], by="tester", reason="switch")
    dc.reset_override("or/dsv4f", by="tester", reason="rollback")

    actions = [item["action"] for item in dc.audit_log()]
    assert actions[:2] == ["reset", "set"]


def test_resolve_and_merge_applies_override(monkeypatch):
    """集成契约：路由层合并完通道后，覆盖必须已经生效。"""
    from gateway.settings import MODEL_CONFIGS
    import gateway.router as router_mod

    rd = FakeRedis()
    monkeypatch.setattr(dc, "rd", rd)
    leaf = "test/override-leaf"
    monkeypatch.setitem(MODEL_CONFIGS, leaf, {
        "model_name": "deepseek/deepseek-v4.1-flash-1017",
        "protocol": "openai-chat-completions",
        "channel": "openrouter",
        "extra_body": {"provider": {"order": ["primeintellect"], "allow_fallbacks": False}},
    })
    dc.set_override(leaf, ["deepseek", "together"], by="tester")

    cfg = dict(MODEL_CONFIGS[leaf])
    cfg["_leaf_model"] = leaf
    merged, _pn = router_mod.resolve_and_merge(cfg, lambda: None)

    assert merged["extra_body"]["provider"]["order"] == ["deepseek", "together"]
    assert merged["_config_override"]["leaf"] == leaf
