#!/usr/bin/env python3
"""Phase 4 叶子级双协议测试。

验证 Channel 声明 protocols 后，resolve_and_merge 按客户端请求协议选择匹配端点。
"""

import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.router import _select_protocol  # noqa: E402
from gateway.providers.channel import Channel, _chan_to_cfg  # noqa: E402


def test_select_protocol_no_channel_protocols():
    """通道未声明 protocols 时使用叶子默认协议。"""
    cfg = {"protocol": "openai-chat-completions"}
    assert _select_protocol(cfg, "openai-responses") == "openai-chat-completions"


def test_select_protocol_exact_match():
    """通道声明 protocols 且精确匹配请求协议。"""
    cfg = {
        "protocol": "openai-chat-completions",
        "_channel_protocols": ["openai-chat-completions", "openai-responses"],
    }
    assert _select_protocol(cfg, "openai-responses") == "openai-responses"


def test_select_protocol_family_match():
    """协议族匹配：openai-chat 匹配 openai-chat-completions。"""
    cfg = {
        "protocol": "openai-responses",
        "_channel_protocols": ["openai-chat-completions", "openai-responses"],
    }
    assert _select_protocol(cfg, "openai-chat") == "openai-chat-completions"


def test_select_protocol_no_match_falls_back():
    """请求协议不在通道 protocols 中时回退到叶子默认协议。"""
    cfg = {
        "protocol": "openai-chat-completions",
        "_channel_protocols": ["openai-chat-completions"],
    }
    assert _select_protocol(cfg, "openai-responses") == "openai-chat-completions"


def test_select_protocol_no_requested():
    """未指定请求协议时使用叶子默认协议。"""
    cfg = {
        "protocol": "openai-chat-completions",
        "_channel_protocols": ["openai-chat-completions", "openai-responses"],
    }
    assert _select_protocol(cfg, None) == "openai-chat-completions"


def test_select_protocol_gemini():
    """Gemini 协议族独立匹配。"""
    cfg = {
        "protocol": "gemini",
        "_channel_protocols": ["gemini", "openai-chat-completions"],
    }
    assert _select_protocol(cfg, "gemini") == "gemini"
    assert _select_protocol(cfg, "openai-chat") == "openai-chat-completions"


def test_chan_to_cfg_exports_protocols():
    """_chan_to_cfg 把 Channel.protocols 导出为 _channel_protocols。"""
    ch = Channel(
        base_url="http://example.com", api_key="key",
        provider="openai-chat-completions",
        protocols=["openai-chat-completions", "openai-responses"],
    )
    cfg = _chan_to_cfg(ch)
    assert cfg["_channel_protocols"] == ["openai-chat-completions", "openai-responses"]


def test_chan_to_cfg_no_protocols():
    """Channel 未声明 protocols 时不导出 _channel_protocols。"""
    ch = Channel(base_url="http://example.com", api_key="key")
    cfg = _chan_to_cfg(ch)
    assert "_channel_protocols" not in cfg


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
