"""PROP-060 策略路由单元测试：得分排序 / 时段 / 健康 / 配额 / 亲和优先 / 尽力而为。

candidates 为叶子模型名；健康/配额状态按叶子 channel 共享。
"""
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, "/opt/llm-gateway")

from gateway.settings import MODEL_CONFIGS
from gateway import upstream_health as uh
from gateway import affinity as aff


DSV4F_CANDIDATES = MODEL_CONFIGS["dsv4f"]["candidates"]
ARK_ONLY = {"ark-jiangyj/dsv4f", "ark-feishu/dsv4f", "ark-doubao/dsv4f"}


def _leaf_channels() -> list:
    out = []
    for c in DSV4F_CANDIDATES:
        cfg = MODEL_CONFIGS.get(c) or {}
        if "candidates" not in cfg and cfg.get("channel"):
            out.append(cfg["channel"])
    return out


def _clear_health():
    channels = _leaf_channels()
    for ch in channels:
        uh.mark_success(ch)
    from gateway.redis import rd
    for ch in channels:
        rd.delete(f"channel:{ch}:quota")


class TestRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gateway import routing
        cls.routing = routing

    def setUp(self):
        _clear_health()

    # --- 得分排序 ---

    def test_oc_preferred_offpeak_choose(self):
        """闲时 oc（¥2.90）得分最高 → 首选 oc（公司 ark 已移出候选）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertEqual(leaf, "oc/dsv4f")
        self.assertEqual(reason, "score=0.850")

    def test_requested_protocol_prefers_matching_leaf(self):
        """同成本候选中，Responses 请求优先 Responses 叶子，Chat 仍优先 Chat 叶子。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            chat_leaf, _ = self.routing.choose(
                DSV4F_CANDIDATES, "dsv4f", None,
                requested_protocol="openai-chat-completions",
            )
            responses_leaf, reason = self.routing.choose(
                DSV4F_CANDIDATES, "dsv4f", None,
                requested_protocol="openai-responses",
            )
        self.assertEqual(chat_leaf, "ark-jiangyj/dsv4f")
        self.assertEqual(responses_leaf, "ark-doubao/dsv4f")
        self.assertIn("protocol=openai-responses", reason)

    def test_primary_ark_first_worktime(self):
        """工作时段个人 ark（0.75）> oc（0.51）→ 首选 ark-jiangyj。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertEqual(leaf, "ark-jiangyj/dsv4f")
        self.assertEqual(reason, "score=0.750")

    def test_personal_ark_boosted_worktime(self):
        """工作时段个人 ark 得分 > 闲时（时段偏好生效）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            work = self.routing.score("ark-jiangyj/dsv4f")
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            off = self.routing.score("ark-jiangyj/dsv4f")
        self.assertGreater(work, off)

    def test_oc_preferred_offpeak_over_personal_ark(self):
        """闲时 oc（¥2.90）> 个人 ark（¥4.60）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            self.assertGreater(self.routing.score("oc/dsv4f"),
                               self.routing.score("ark-jiangyj/dsv4f"))

    # --- ark/dsv4f：仅 3 个 ark 账号候选 ---

    def test_ark_dsv4f_candidates_are_ark_only(self):
        """ark/dsv4f 与 dsv4f 相似（策略路由），但候选仅限 3 个 ark 账号。"""
        self.assertEqual(set(MODEL_CONFIGS["ark/dsv4f"]["candidates"]), ARK_ONLY)
        self.assertEqual(MODEL_CONFIGS["ark/dsv4f"]["max_tokens"],
                         MODEL_CONFIGS["dsv4f"]["max_tokens"])

    def test_ark_dsv4f_chooses_healthy_ark(self):
        """健康时 ark/dsv4f 必选中 3 个 ark 账号之一，不会越界到 oc/or/ds。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            leaf, reason = self.routing.choose(MODEL_CONFIGS["ark/dsv4f"]["candidates"], "ark/dsv4f", None)
        self.assertIn(leaf, ARK_ONLY)
        self.assertEqual(reason, "score=0.750")

    def test_ark_dsv4f_affinity_only_ark(self):
        """亲和固定到非 ark 叶子时不生效（不在候选内），仍从 ark 里选。"""
        aff.set("ark/dsv4f", "sess-ark", "ds/flash")
        leaf, _ = self.routing.choose(MODEL_CONFIGS["ark/dsv4f"]["candidates"], "ark/dsv4f", "sess-ark")
        self.assertIn(leaf, ARK_ONLY)
        aff.clear("ark/dsv4f", "sess-ark")

    # --- 健康 ---

    def test_primary_ark_cooled_fails_to_second_ark(self):
        """工作时段首选 ark-jiangyj 429 冷却 → 切同分次选 ark-feishu。"""
        uh.mark_failure("ark-jiangyj", "429")
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertEqual(leaf, "ark-feishu/dsv4f")
        self.assertEqual(reason, "score=0.750")

    def test_all_cooled_falls_back(self):
        """全冷却 → 尽力而为（最近到期），不抛异常。"""
        for ch in _leaf_channels():
            uh.mark_failure(ch, "429")
        leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertIn(leaf, DSV4F_CANDIDATES)
        self.assertEqual(reason, "all-cooled-fallback")

    # --- 配额 ---

    def test_quota_exhausted_excludes(self):
        """配额耗尽（quota used=total）→ 得分为 0 被排除。"""
        from gateway.redis import rd
        rd.hset("channel:opencode:quota", mapping={"used": "100", "total": "100"})
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            leaf, _ = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertNotEqual(leaf, "oc/dsv4f")
        rd.delete("channel:opencode:quota")

    # --- 亲和优先 ---

    def test_affinity_pinned_reused(self):
        """亲和已固定某叶子（健康）→ 优先复用，即便它非最高分。"""
        aff.set("dsv4f", "sess-1", "ds/flash")
        leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", "sess-1")
        self.assertEqual(leaf, "ds/flash")
        self.assertEqual(reason, "affinity")
        aff.clear("dsv4f", "sess-1")

    def test_affinity_cooled_breaks(self):
        """亲和叶子通道冷却 → 打破亲和，按得分选别的。"""
        uh.mark_failure("deepseek", "429")
        aff.set("dsv4f", "sess-2", "ds/flash")
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            leaf, _ = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", "sess-2")
        self.assertNotEqual(leaf, "ds/flash")
        aff.clear("dsv4f", "sess-2")


if __name__ == "__main__":
    unittest.main()
