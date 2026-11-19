"""PROP-060 策略路由单元测试：得分排序 / 时段 / 健康 / 配额 / 亲和优先 / 尽力而为。

candidates 为叶子模型名；健康/配额状态按叶子 channel 共享。
"""
import sys
import time
import unittest
from unittest import mock

import pytest

pytest.skip("PROP-090：score/choose/亲和已删除，改由 resolver 有序计划覆盖", allow_module_level=True)

sys.path.insert(0, "/opt/llm-gateway")

from gateway.settings import MODEL_CONFIGS
from gateway import upstream_health as uh
from gateway import affinity as aff


DSV4F_CANDIDATES = MODEL_CONFIGS["dsv4f"]["candidates"]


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

    def test_dsv4f_candidates_exclude_ark(self):
        """DSF 普通与 none 档均不再包含已弃用的 Ark 上游。"""
        self.assertEqual(DSV4F_CANDIDATES, ["or/dsv4f", "ds/flash"])
        self.assertEqual(MODEL_CONFIGS["dsv4f:none"]["candidates"], DSV4F_CANDIDATES)

    def test_or_preferred_offpeak_choose(self):
        """闲时 OpenRouter 得分高于官方 DeepSeek，选择 OpenRouter。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertEqual(leaf, "or/dsv4f")
        self.assertEqual(reason, "score=0.420")

    def test_requested_protocol_prefers_matching_leaf(self):
        """同协议加分：Chat 请求下 Chat 叶子分更高，Responses 请求下 Responses 叶子分更高。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            or_chat = self.routing.score("or/dsv4f", "openai-chat-completions")
            or_resp = self.routing.score("or/dsv4f", "openai-responses")
            deepseek_chat = self.routing.score("ds/flash", "openai-chat-completions")
            deepseek_resp = self.routing.score("ds/flash", "openai-responses")
        self.assertGreater(or_chat, or_resp)
        self.assertGreater(deepseek_resp, deepseek_chat)

    def test_openrouter_preferred_worktime_choose(self):
        """工作时段 OpenRouter（0.42）得分高于官方 DeepSeek（0.25）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="09:30"):
            leaf, reason = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
        self.assertEqual(leaf, "or/dsv4f")
        self.assertEqual(reason, "score=0.420")

    def test_or_preferred_offpeak_over_deepseek(self):
        """闲时 OpenRouter（0.42）> 官方 DeepSeek（0.25）。"""
        with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
            self.assertGreater(self.routing.score("or/dsv4f"),
                               self.routing.score("ds/flash"))

    # --- 健康 ---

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
        # 用 openrouter 通道测试配额排除（或/dsv4f 属于 openrouter 通道）
        rd.hset("channel:openrouter:quota", mapping={"used": "100", "total": "100"})
        # 临时给 openrouter 通道设 quota_threshold 以启用配额检查
        from gateway.providers.channel import CHANNELS
        ch = CHANNELS["openrouter"]
        orig_threshold = ch.quota_threshold
        ch.quota_threshold = 0.2
        try:
            with mock.patch("gateway.routing.time.strftime", return_value="20:00"):
                leaf, _ = self.routing.choose(DSV4F_CANDIDATES, "dsv4f", None)
            self.assertNotEqual(leaf, "or/dsv4f")
        finally:
            ch.quota_threshold = orig_threshold
            rd.delete("channel:openrouter:quota")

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


class TestTimeWindowsAndWeights(unittest.TestCase):
    """时段窗口（含跨零点）与别名级权重。"""

    def test_time_factor_overnight_window(self):
        from types import SimpleNamespace
        from gateway.routing import _time_factor

        ch = SimpleNamespace(time_windows={"18:00-08:00": 1.0, "_default": 0.5})
        with mock.patch("gateway.routing.time.strftime", return_value="23:30"):
            self.assertEqual(_time_factor(ch), 1.0)
        with mock.patch("gateway.routing.time.strftime", return_value="03:00"):
            self.assertEqual(_time_factor(ch), 1.0)
        with mock.patch("gateway.routing.time.strftime", return_value="12:00"):
            self.assertEqual(_time_factor(ch), 0.5)

    def test_time_factor_normal_window(self):
        from types import SimpleNamespace
        from gateway.routing import _time_factor

        ch = SimpleNamespace(time_windows={"09:00-12:00": 1.0, "_default": 0.6})
        with mock.patch("gateway.routing.time.strftime", return_value="10:00"):
            self.assertEqual(_time_factor(ch), 1.0)
        with mock.patch("gateway.routing.time.strftime", return_value="13:00"):
            self.assertEqual(_time_factor(ch), 0.6)

    def test_choose_applies_weights(self):
        from gateway import routing

        scores = {"a": 0.50, "b": 0.40}
        with mock.patch.object(routing, "score", side_effect=lambda leaf, proto=None: scores.get(leaf, 0.0)):
            leaf, reason = routing.choose(["a", "b"], "m", None, None, {"b": 1.5})
        self.assertEqual(leaf, "b")
        self.assertIn("w=1.50", reason)

    def test_choose_without_weights_uses_raw_score(self):
        from gateway import routing

        scores = {"a": 0.50, "b": 0.40}
        with mock.patch.object(routing, "score", side_effect=lambda leaf, proto=None: scores.get(leaf, 0.0)):
            leaf, reason = routing.choose(["a", "b"], "m", None)
        self.assertEqual(leaf, "a")
        self.assertNotIn("w=", reason)
