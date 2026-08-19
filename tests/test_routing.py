"""PROP-060 策略路由单元测试：得分排序 / 时段 / 健康 / 配额 / 亲和优先 / 尽力而为。"""
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, "/opt/llm-gateway")

from gateway.settings import UPSTREAMS, MODEL_CONFIGS
from gateway import upstream_health as uh
from gateway import affinity as aff


DSV4F_UPSTREAMS = MODEL_CONFIGS["dsv4f"]["upstreams"]


def _clear_health():
    for u in DSV4F_UPSTREAMS:
        uh.mark_success(u)
        uh.record_refresh(u, 0)
    # 清 quota
    from gateway.redis import rd
    for u in DSV4F_UPSTREAMS:
        rd.delete(f"up:{u}:quota")


class TestRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gateway import routing
        cls.routing = routing

    def setUp(self):
        _clear_health()

    # --- 得分排序 ---

    def test_company_ark_always_first_offpeak(self):
        """闲时公司 ark（¥0 免费）得分最高 → 首选。"""
        with mock.patch("gateway.routing.time.strftime", return_value="18:00"):
            uid, reason = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", None)
        self.assertEqual(uid, "ark-zdht")

    def test_company_ark_first_worktime(self):
        """工作时段公司 ark 仍首选（免费 > 一切）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            uid, _ = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", None)
        self.assertEqual(uid, "ark-zdht")

    def test_personal_ark_boosted_worktime(self):
        """工作时段个人 ark 得分 > 闲时（时段偏好生效）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            work = self.routing.score("ark-coding-plan")
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            off = self.routing.score("ark-coding-plan")
        self.assertGreater(work, off)

    def test_oc_preferred_offpeak_over_personal_ark(self):
        """闲时 oc（¥2.90）> 个人 ark（¥4.60）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            self.assertGreater(self.routing.score("oc-dsv4f"),
                               self.routing.score("ark-coding-plan"))

    # --- 健康 ---

    def test_cooled_company_ark_fails_to_oc(self):
        """公司 ark 429 冷却 → 闲时切 oc。"""
        uh.mark_failure("ark-zdht", "429")
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            uid, reason = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", None)
        self.assertEqual(uid, "oc-dsv4f")
        self.assertEqual(reason, "score=0.850")

    def test_all_cooled_falls_back(self):
        """全冷却 → 尽力而为（最近到期），不抛异常。"""
        for u in DSV4F_UPSTREAMS:
            uh.mark_failure(u, "429")
        uid, reason = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", None)
        self.assertIn(uid, DSV4F_UPSTREAMS)
        self.assertEqual(reason, "all-cooled-fallback")

    # --- 配额 ---

    def test_quota_exhausted_excludes(self):
        """配额耗尽（quota used=total）→ 得分为 0 被排除。"""
        from gateway.redis import rd
        rd.hset("up:oc-dsv4f:quota", mapping={"used": "100", "total": "100"})
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            uid, _ = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", None)
        self.assertNotEqual(uid, "oc-dsv4f")
        rd.delete("up:oc-dsv4f:quota")

    # --- 亲和优先 ---

    def test_affinity_pinned_reused(self):
        """亲和已固定某上游（健康）→ 优先复用，即便它非最高分。"""
        aff.set("dsv4f", "sess-1", "deepseek-official")
        uid, reason = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", "sess-1")
        self.assertEqual(uid, "deepseek-official")
        self.assertEqual(reason, "affinity")
        aff.clear("dsv4f", "sess-1")

    def test_affinity_cooled_breaks(self):
        """亲和上游冷却 → 打破亲和，按得分选别的。"""
        uh.mark_failure("deepseek-official", "429")
        aff.set("dsv4f", "sess-2", "deepseek-official")
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            uid, _ = self.routing.choose(DSV4F_UPSTREAMS, "dsv4f", "sess-2")
        self.assertNotEqual(uid, "deepseek-official")
        aff.clear("dsv4f", "sess-2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
