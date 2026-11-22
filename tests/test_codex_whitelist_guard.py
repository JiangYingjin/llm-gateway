"""`/codex` 面白名单守卫（消除未知模型静默兜底到 OpenRouter）。

背景：`/codex/responses` 复用 `openai_responses` handler，此前不校验白名单；
未注册模型名会经 `ModelRouter._route_fallback` 落到 OpenRouter→OpenAI 官方，
请求成功但上游/计费路径都不是预期的那条。本测试锁定「显式 400」行为。
"""
import pytest

from gateway.adapters.responses import _codex_whitelist_error, _is_codex_surface
from gateway.settings import CODEX_MODEL_SLUGS, MODEL_ALIASES, MODEL_CONFIGS


class _FakeURL:
    def __init__(self, path):
        self.path = path


class _FakeRequest:
    def __init__(self, path):
        self.url = _FakeURL(path)


# ---- surface 识别 ----

@pytest.mark.parametrize("path,expected", [
    ("/codex/responses", True),
    ("/codex/v1/responses", True),
    ("/codex/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/chat/completions", False),
    ("/cpa/v1/responses", False),
])
def test_is_codex_surface(path, expected):
    assert _is_codex_surface(_FakeRequest(path)) is expected


# ---- 白名单判定 ----

def test_all_whitelist_slugs_pass_guard():
    """白名单内每个 slug 都必须放行（否则自身功能回归）。"""
    for slug in CODEX_MODEL_SLUGS:
        assert _codex_whitelist_error(slug) is None, f"{slug} 被误拒"


def test_alias_resolving_into_whitelist_passes():
    """别名（如 main/dsf → dsv4f）解析后命中白名单应放行。"""
    for alias in MODEL_ALIASES:
        if alias in CODEX_MODEL_SLUGS:
            assert _codex_whitelist_error(alias) is None


def test_unknown_model_denied():
    for bad in ("gpt-5.6-luna", "ark/flash", "totally-made-up", "ark/dsv4f-typo"):
        err = _codex_whitelist_error(bad)
        assert err is not None, f"{bad} 应被拒绝"
        assert "白名单" in err


def test_empty_model_passes_guard():
    """model 缺失交由下游既有逻辑处理，守卫不越权报错。"""
    assert _codex_whitelist_error("") is None


def test_whitelist_entries_all_registered():
    """白名单每条都必须已注册（与 settings.py 启动校验同源）。"""
    for slug in CODEX_MODEL_SLUGS:
        assert slug in MODEL_CONFIGS or slug in MODEL_ALIASES, slug
