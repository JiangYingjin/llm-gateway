"""限流类 failover 的通知合并：同一叶子窗口内只推一条，其余只记日志。"""
import sys

import pytest

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway import failover
from gateway.redis import rd


@pytest.fixture(autouse=True)
def _clean():
    for ep in ("or-pi/dsf-test-notify", "or-ali/dsf-test-notify"):
        rd.delete(f"notify:quota:{ep}")
    yield
    for ep in ("or-pi/dsf-test-notify", "or-ali/dsf-test-notify"):
        rd.delete(f"notify:quota:{ep}")


def test_quota_failover_notifies_once_per_window(monkeypatch):
    sent = []
    monkeypatch.setattr(failover, "_post_notify", lambda data: sent.append(data) or 200)

    ep = "or-pi/dsf-test-notify"
    for _ in range(5):
        failover.notify_failover("dsf", ep, "or-ali/dsf", "quota: 429 rate_limited shared_pool")

    # 线程是 daemon 起异步发送，等它们跑完
    import time
    deadline = time.time() + 2
    while time.time() < deadline and len(sent) < 1:
        time.sleep(0.02)
    time.sleep(0.2)

    assert len(sent) == 1
    assert "or-pi/dsf-test-notify" in sent[0].decode("utf-8")


def test_non_quota_failover_notifies_every_time(monkeypatch):
    sent = []
    monkeypatch.setattr(failover, "_post_notify", lambda data: sent.append(data) or 200)

    ep = "or-ali/dsf-test-notify"
    for _ in range(3):
        failover.notify_failover("dsf", ep, "ds/flash", "retryable: HTTP 503 upstream unavailable")

    import time
    deadline = time.time() + 2
    while time.time() < deadline and len(sent) < 3:
        time.sleep(0.02)

    assert len(sent) == 3
