"""路由原因（route_reason）落库回归测试。

来源：`routing.choose()` 的第二个返回值（affinity / score=0.830 / all-cooled-fallback）。
用途：验证时段策略是否真的生效——只看落点不够，要看「为什么」。
"""

from gateway.logging import usage as usage_logging


def _capture(monkeypatch):
    captured = {}

    def fake_exec(sql, args):
        captured["sql"] = sql
        captured["args"] = args

    monkeypatch.setattr(usage_logging, "mysql_exec", fake_exec)
    monkeypatch.setattr(usage_logging, "_get_rate", lambda: 6.7)
    return captured


def test_usage_row_writes_upstream_provider_and_route_reason(monkeypatch):
    captured = _capture(monkeypatch)
    usage_logging._write_row(
        model_name="dsf", prompt_tokens=100, completion_tokens=10, ttft=1.0,
        elapsed_time=2.0, tps=50.0, cost_usd=0.001, cost_prompt_usd=0.0008,
        cost_completion_usd=0.0002, request_id="rid", cache_read_tokens=90,
        log_type="", leaf_model="or/dsv4f", status="ok",
        upstream_provider="Alibaba", route_reason="score=0.830",
    )
    assert "route_reason" in captured["sql"]
    assert captured["args"][-2] == "Alibaba"
    assert captured["args"][-1] == "score=0.830"


def test_usage_row_nulls_empty_strings(monkeypatch):
    captured = _capture(monkeypatch)
    usage_logging._write_row(
        model_name="dsf", prompt_tokens=100, completion_tokens=10, ttft=1.0,
        elapsed_time=2.0, tps=50.0, cost_usd=0.001, cost_prompt_usd=0.0008,
        cost_completion_usd=0.0002, request_id="rid", cache_read_tokens=90,
        log_type="", leaf_model="or/dsv4f", status="ok",
    )
    assert captured["args"][-2] is None
    assert captured["args"][-1] is None
