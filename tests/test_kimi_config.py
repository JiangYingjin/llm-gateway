#!/usr/bin/env python3
"""Kimi Coding Plan 模型配置与 Responses 路由回归测试。"""

import sys

import pytest

pytest.skip("2026-11-19 kimi 通道全量停用，模型/别名/通道/定价函数已注释", allow_module_level=True)

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.openai_responses import _build_payload
from gateway.router import ModelRouter
from gateway.settings import _pricing_kimi_k28_api, _pricing_kimi_k28_highspeed, _pricing_kimi_k3_api


def route(model):
    return ModelRouter(
        model,
        msgs=[{"role": "user", "content": "hi"}],
        tools=[],
        tool_choice="auto",
        affinity_key=lambda: None,
    ).route()


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"✅ {name}")


async def main():
    provider, cfg, _protocol, preset, _rule = route("kimi")
    check("kimi 别名解析到 K2.8", preset == "kimi/k2.8")
    check("kimi 别名映射官方模型 ID", cfg["model_name"] == "kimi-for-coding")

    provider, cfg, _protocol, _preset, _rule = route("kimi/k3")
    check("kimi/k3 使用 Responses", type(provider).__name__ == "OpenAIResponsesProtocol")
    check("kimi/k3 使用官方模型 ID", cfg["model_name"] == "k3")
    check("kimi/k3 使用 kimi 通道", cfg["channel"] == "kimi")
    check("kimi/k3 默认 high 思考", cfg["reasoning"] == {"effort": "high"})

    provider, cfg, _protocol, _preset, _rule = route("kimi/k2.8")
    check("kimi/k2.8 使用 Responses", type(provider).__name__ == "OpenAIResponsesProtocol")
    check("kimi/k2.8 映射稳定模型 ID", cfg["model_name"] == "kimi-for-coding")

    provider, cfg, _protocol, preset, _rule = route("kimi/k2.8-fast")
    check("kimi/k2.8-fast 解析到 HighSpeed", preset == "kimi/k2.8-highspeed")
    check("kimi/k2.8-fast 映射官方模型 ID", cfg["model_name"] == "kimi-for-coding-highspeed")

    payload = await _build_payload(
        {"model_name": "k3", "reasoning": {"effort": "high"}},
        "k3",
        [{"role": "user", "content": "hi"}],
        [],
        "auto",
    )
    check("Responses 请求包含 reasoning effort", payload["reasoning"] == {"effort": "high"})
    check("Responses 请求包含 input", payload["input"][0]["type"] == "message")

    k3_cost = _pricing_kimi_k3_api(1_000_000, 1_000_000)
    check("K3 API 参考价为 $3/$15 每百万 token", k3_cost["input_usd"] == 3.0 and k3_cost["completion_usd"] == 15.0)
    k28_cost = _pricing_kimi_k28_api(1_000_000, 1_000_000, 100_000)
    check("K2.8 API 参考价包含缓存折扣", k28_cost["cache_read_usd"] == 0.019 and abs(k28_cost["total_usd"] - 4.874) < 1e-12)
    highspeed_cost = _pricing_kimi_k28_highspeed(1_000_000, 1_000_000, 100_000)
    check("K2.8 HighSpeed 按 3 倍额度计价", abs(highspeed_cost["total_usd"] - k28_cost["total_usd"] * 3) < 1e-12)
    print("✅ Kimi 配置测试通过")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
