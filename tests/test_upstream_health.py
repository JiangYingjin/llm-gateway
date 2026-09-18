"""PROP-050.3 配额重置恢复机制测试：从 429 错误消息解析重置时刻 → 精确冷却到重置点。"""
import sys
import time
import unittest

sys.path.insert(0, "/opt/llm-gateway")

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
        """无重置消息 → 用指数退避（初始窗口）。"""
        uid = "ark-test-backoff"
        rd.delete(uh._key(uid))
        uh.mark_failure(uid, "generic 429")
        window = int(rd.hget(uh._key(uid), "window") or 0)
        self.assertEqual(window, uh.UP_INITIAL_WINDOW)
        rd.delete(uh._key(uid))


if __name__ == "__main__":
    unittest.main(verbosity=2)
