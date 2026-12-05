"""PROP-050.3 配额重置恢复机制测试：从 429 错误消息解析重置时刻 → 精确冷却到重置点。"""
import sys
import time
import unittest

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway import upstream_health as uh
from gateway.redis import rd


class TestResetRecovery(unittest.TestCase):
    def test_parse_ark_5h_reset(self):
        """方舟 5h 配额消息 → 解析到正确的北京时间 epoch。"""
        msg = ("You have exceeded the 5-hour usage quota. "
               "It will reset at 2026-08-19 19:56:07 +0800 CST.")
        reset = uh._parse_reset_at(msg)
        self.assertIsNotNone(reset)
        # 转回北京时间
        self.assertEqual(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(reset)),
                         "2026-08-19 19:56:07")

    def test_parse_ark_weekly_reset(self):
        """周限制消息解析。"""
        reset = uh._parse_reset_at("It will reset at 2026-08-24 00:00:00 +0800 CST.")
        self.assertEqual(time.strftime("%Y-%m-%d %H:%M", time.localtime(reset)),
                         "2026-08-24 00:00")

    def test_parse_negative_timezone(self):
        """负时区偏移解析。"""
        reset = uh._parse_reset_at("It will reset at 2026-08-19 08:00:00 -0400 EDT.")
        self.assertIsNotNone(reset)
        # -0400 → 北京时间 (UTC+8) 应为 2026-08-19 20:00
        self.assertEqual(time.strftime("%Y-%m-%d %H:%M", time.localtime(reset)),
                         "2026-08-19 20:00")

    def test_parse_no_reset(self):
        """无重置消息 → None。"""
        self.assertIsNone(uh._parse_reset_at("just an error"))

    def test_mark_failure_waits_until_reset(self):
        """mark_failure 收到重置消息 → 精确冷却到重置时刻（而非指数退避）。"""
        uid = "ark-test-reset-e2e"
        rd.delete(uh._key(uid))
        msg = "It will reset at 2026-08-19 19:56:07 +0800 CST."
        expected = uh._parse_reset_at(msg)
        now = uh._parse_reset_at("It will reset at 2026-08-19 19:00:00 +0800 CST.")
        uh.mark_failure(uid, msg, now=now)
        cu = float(rd.hget(uh._key(uid), "cooldown_until") or 0)
        self.assertAlmostEqual(cu, expected, delta=5)
        rd.delete(uh._key(uid))

    def test_mark_failure_no_reset_uses_backoff(self):
        """429（限流类）→ 软冷却，首轮用 UP_QUOTA_INITIAL_WINDOW。"""
        uid = "ark-test-backoff"
        rd.delete(uh._key(uid))
        uh.mark_failure(uid, "generic 429")
        self.assertEqual(int(rd.hget(uh._key(uid), "window") or 0), uh.UP_QUOTA_INITIAL_WINDOW)
        self.assertEqual(rd.hget(uh._key(uid), "soft"), "1")
        rd.delete(uh._key(uid))

    def test_mark_failure_5xx_keeps_hard_window(self):
        """5xx 等非限流失败 → 硬冷却，首轮仍是 UP_INITIAL_WINDOW。"""
        uid = "ark-test-backoff-5xx"
        rd.delete(uh._key(uid))
        uh.mark_failure(uid, "HTTP 503: upstream unavailable")
        self.assertEqual(int(rd.hget(uh._key(uid), "window") or 0), uh.UP_INITIAL_WINDOW)
        self.assertEqual(rd.hget(uh._key(uid), "soft"), "0")
        rd.delete(uh._key(uid))

    def test_retry_after_parsed_from_message(self):
        """协议层把上游 Retry-After 附在错误文本里 → 直接按它冷却。"""
        uid = "ark-test-retry-after"
        rd.delete(uh._key(uid))
        uh.mark_failure(uid, "x API error (429): rate limited [retry_after=7]")
        self.assertEqual(int(rd.hget(uh._key(uid), "window") or 0), 7)
        self.assertEqual(int(rd.hget(uh._key(uid), "retry_after") or 0), 7)
        rd.delete(uh._key(uid))


class TestSoftCooldownProbe(unittest.TestCase):
    """软冷却：窗口内只放行单个探测请求，探通即恢复。"""

    EP = "or-pi/dsf-test-soft"

    def setUp(self):
        rd.delete(uh._ep_key(self.EP))
        rd.delete(uh._probe_key(self.EP))

    def tearDown(self):
        rd.delete(uh._ep_key(self.EP))
        rd.delete(uh._probe_key(self.EP))

    def test_hard_cooldown_blocks_all(self):
        uh.mark_endpoint_failure(self.EP, "HTTP 503: bad gateway")
        self.assertFalse(uh.is_endpoint_healthy(self.EP))
        self.assertFalse(uh.is_endpoint_healthy(self.EP))

    def test_soft_cooldown_allows_single_probe_per_window(self):
        uh.mark_endpoint_failure(self.EP, "429 rate_limited shared_pool")
        # 第一个请求去试水，其余继续走备用端点
        self.assertTrue(uh.is_endpoint_healthy(self.EP))
        self.assertFalse(uh.is_endpoint_healthy(self.EP))
        self.assertFalse(uh.is_endpoint_healthy(self.EP))

    def test_success_after_probe_restores_immediately(self):
        uh.mark_endpoint_failure(self.EP, "429 rate_limited")
        self.assertTrue(uh.is_endpoint_healthy(self.EP))          # 探测请求
        uh.mark_endpoint_success(self.EP)
        self.assertTrue(uh.is_endpoint_healthy(self.EP))
        self.assertTrue(uh.is_endpoint_healthy(self.EP))

    def test_repeated_failures_escalate_window(self):
        uh.mark_endpoint_failure(self.EP, "429 rate_limited")
        self.assertEqual(int(rd.hget(uh._ep_key(self.EP), "window") or 0), uh.UP_QUOTA_INITIAL_WINDOW)
        uh.mark_endpoint_failure(self.EP, "429 rate_limited")
        self.assertEqual(int(rd.hget(uh._ep_key(self.EP), "window") or 0), uh.UP_QUOTA_INITIAL_WINDOW * 2)
        uh.mark_endpoint_failure(self.EP, "429 rate_limited")
        self.assertEqual(int(rd.hget(uh._ep_key(self.EP), "window") or 0), uh.UP_QUOTA_INITIAL_WINDOW * 4)

    def test_recovery_duration_recorded(self):
        """冷却起点留存，恢复时能算出实际坏了多久。"""
        now = 1_000_000.0
        uh.mark_endpoint_failure(self.EP, "429 rate_limited", now=now)
        self.assertEqual(int(rd.hget(uh._ep_key(self.EP), "cool_started") or 0), int(now))
        uh.mark_endpoint_failure(self.EP, "429 rate_limited", now=now + 5)
        self.assertEqual(int(rd.hget(uh._ep_key(self.EP), "cool_started") or 0), int(now))


if __name__ == "__main__":
    unittest.main(verbosity=2)
