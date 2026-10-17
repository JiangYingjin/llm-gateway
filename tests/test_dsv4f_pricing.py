"""DeepSeek V4.1 Flash 官方峰谷单价回归测试。"""

import time

import pytest

from gateway import settings


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (10, {"total_usd": 1.4412, "input_usd": 0.24, "completion_usd": 1.2, "cache_read_usd": 0.0012}),
        (20, {"total_usd": 0.7206, "input_usd": 0.12, "completion_usd": 0.6, "cache_read_usd": 0.0006}),
    ],
)
def test_dsv4f_pricing_uses_current_official_usd_rates(monkeypatch, hour, expected):
    monday = time.struct_time((2026, 10, 19, hour, 0, 0, 0, 292, -1))
    monkeypatch.setattr(settings.time, "localtime", lambda: monday)

    actual = settings._pricing_dsv4f(1_000_000, 1_000_000, 200_000)

    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)
