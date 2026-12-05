"""Retry-After 透传：传输层解析响应头 → 协议层附进错误文本 → 健康状态按它冷却。"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.transport import UpstreamHTTPError, parse_retry_after


def test_parse_retry_after_seconds():
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after(" 3.5 ") == 3.5


def test_parse_retry_after_absent_or_invalid():
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None  # HTTP-date 交给退避兜底
    assert parse_retry_after("0") is None


def test_upstream_http_error_carries_retry_after():
    err = UpstreamHTTPError(429, "rate limited", 9)
    assert err.status == 429
    assert err.retry_after == 9

    plain = UpstreamHTTPError(503, "down")
    assert plain.retry_after is None
