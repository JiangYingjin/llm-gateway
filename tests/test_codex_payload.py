#!/usr/bin/env python3
"""Codex 请求体构造单测（PROP-084 复刻 Pi buildRequestBody 字段逐项校验，不请求网络）。

验证：Codex 路径（oauth_provider）请求体包含 Pi 一致字段
（store:false / text.verbosity / include / prompt_cache_key / tool_choice / parallel_tool_calls /
 instructions，input 不含 system/developer）；非 Codex 路径不受影响（max_output_tokens 等）。
"""
import asyncio
import math
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.openai_responses import _build_payload, _extract_instructions, _pi_user_agent
from gateway.settings import LUNA_MODEL_NAME, _pricing_luna, _pricing_luna_fast


def _cfg(**kw):
    c = {"model_name": "gpt-5.6-luna", "reasoning": {"effort": "medium"}}
    c.update(kw)
    return c


def test_codex_body_fields():
    """Codex 请求体包含 Pi buildRequestBody 全部关键字段。"""
    msgs = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "请记住：字母 A 代表 1738。"},
    ]
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         msgs, [], "auto", session="sess_1"))
    assert payload["store"] is False
    assert payload["text"] == {"verbosity": "low"}
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is True
    # Pi 实测（劫持）：prompt_cache_key = session id 原值（含非 UUID），不派生
    assert payload["prompt_cache_key"] == "sess_1"
    assert payload["instructions"] == "You are a coding assistant."
    assert "max_output_tokens" not in payload, "Codex 不支持 max_output_tokens"
    # input 不含 system/developer（Pi includeSystemPrompt:false）；user 消息省略 type:message（Pi 一致）
    roles = {it.get("role") for it in payload["input"] if it.get("type") == "message"}
    assert "system" not in roles and "developer" not in roles
    user_items = [it for it in payload["input"] if it.get("role") == "user"]
    assert user_items and "type" not in user_items[0], "user 消息应省略 type:message（复刻 Pi）"
    assert "summary" in payload["reasoning"]
    assert payload["reasoning"]["summary"] == "auto"
    print("PASS test_codex_body_fields")


def test_codex_reasoning_input_uses_summary():
    msgs = [
        {"role": "assistant", "content": "answer", "reasoning_content": "private thought"},
        {"role": "user", "content": "next"},
    ]
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         msgs, [], "auto", session="sess_1"))
    reasoning_items = [item for item in payload["input"] if item.get("type") == "reasoning"]
    assert reasoning_items == [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "private thought"}]}]
    assert "content" not in reasoning_items[0]
    print("PASS test_codex_reasoning_input_uses_summary")


def test_prompt_cache_key_raw_session():
    """session_id 原样用作 prompt_cache_key（Pi 实测：非 UUID 也原样，不派生）。"""
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         [{"role": "user", "content": "hi"}], [], "auto",
                                         session="multi-turn-test-2026-0903"))
    assert payload["prompt_cache_key"] == "multi-turn-test-2026-0903"
    print("PASS test_prompt_cache_key_raw_session")


def test_codex_instructions_default():
    """无 system 消息 → instructions 默认 'You are a helpful assistant.'（Pi 一致）。"""
    msgs = [{"role": "user", "content": "hi"}]
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         msgs, [], "auto"))
    assert payload["instructions"] == "You are a helpful assistant."
    print("PASS test_codex_instructions_default")


def test_codex_no_session_no_prompt_cache_key():
    """无 session → 不设 prompt_cache_key。"""
    msgs = [{"role": "user", "content": "hi"}]
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         msgs, [], "auto"))
    assert "prompt_cache_key" not in payload
    print("PASS test_codex_no_session_no_prompt_cache_key")


def test_codex_empty_input_has_placeholder():
    payload = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"), "gpt-5.6-luna",
                                         [{"role": "system", "content": "system only"}], [], "auto"))
    assert payload["input"]
    assert payload["input"][0]["role"] == "user"
    print("PASS test_codex_empty_input_has_placeholder")


def test_non_codex_unchanged():
    """非 Codex 上游（deepseek 等）不受影响：保留 max_output_tokens、无 Codex 字段。"""
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    payload = asyncio.run(_build_payload(_cfg(), "deepseek-v4-flash", msgs, [], "auto"))
    assert payload["max_output_tokens"] == 8192
    assert "store" not in payload and "text" not in payload and "include" not in payload
    assert "instructions" not in payload
    # 非 Codex 仍把 system 消息保留在 input
    roles = {it.get("role") for it in payload["input"] if it.get("type") == "message"}
    assert "system" in roles
    print("PASS test_non_codex_unchanged")


def test_service_tier_injected():
    """Codex Fast mode：config.service_tier=priority → payload 注入 service_tier；缺省不注入。"""
    msgs = [{"role": "user", "content": "hi"}]
    with_tier = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex", service_tier="priority"),
                                           "gpt-5.6-luna", msgs, [], "auto"))
    assert with_tier["service_tier"] == "priority"
    no_tier = asyncio.run(_build_payload(_cfg(oauth_provider="openai-codex"),
                                         "gpt-5.6-luna", msgs, [], "auto"))
    assert "service_tier" not in no_tier, "未配置 service_tier 时不应注入"
    # 非 Codex 路径也不应注入
    non_codex = asyncio.run(_build_payload(_cfg(), "deepseek-v4-flash", msgs, [], "auto"))
    assert "service_tier" not in non_codex
    print("PASS test_service_tier_injected")


def test_luna_fast_pricing_is_double():
    standard = _pricing_luna(1_000_000, 1_000_000, 400_000)
    fast = _pricing_luna_fast(1_000_000, 1_000_000, 400_000)
    assert math.isclose(standard["total_usd"], 0.564)
    assert math.isclose(standard["input_usd"], 0.06)
    assert math.isclose(standard["completion_usd"], 0.5)
    assert math.isclose(standard["cache_read_usd"], 0.004)
    for key in ("total_usd", "input_usd", "completion_usd", "cache_read_usd"):
        assert fast[key] == standard[key] * 2, (key, standard, fast)
    print("PASS test_luna_fast_pricing_is_double")


def test_luna_gateway_model_is_gpt6():
    assert LUNA_MODEL_NAME == "gpt-6-luna"
    print("PASS test_luna_gateway_model_is_gpt6")


def test_pi_user_agent():
    """UA 为动态 pi (<platform> <release>; <arch>)，非硬编码简版。"""
    ua = _pi_user_agent()
    assert ua.startswith("pi ("), ua
    assert ua.count(";") == 1 and ua.endswith(")"), ua
    assert "linux" in ua or "darwin" in ua or "windows" in ua, ua
    print(f"PASS test_pi_user_agent: {ua}")


def test_extract_instructions():
    """instructions 提取：拼接 system/developer 文本。"""
    msgs = [
        {"role": "system", "content": "A"},
        {"role": "user", "content": "hi"},
        {"role": "developer", "content": [{"type": "text", "text": "B"}]},
    ]
    assert _extract_instructions(msgs) == "A\nB"
    assert _extract_instructions([{"role": "user", "content": "hi"}]) == "You are a helpful assistant."
    print("PASS test_extract_instructions")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
