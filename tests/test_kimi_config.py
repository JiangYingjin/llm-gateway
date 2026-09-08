#!/usr/bin/env python3
"""Kimi Coding Plan 模型配置与 Responses 路由回归测试。"""

import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.providers.openai_responses import _build_payload
from gateway.router import ModelRouter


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
    provider, cfg, _protocol, _preset, _rule = route("kimi/k3")
    check("kimi/k3 使用 Responses", type(provider).__name__ == "OpenAIResponsesProtocol")
    check("kimi/k3 使用官方模型 ID", cfg["model_name"] == "k3")
    check("kimi/k3 使用 kimi 通道", cfg["channel"] == "kimi")
    check("kimi/k3 默认 high 思考", cfg["reasoning"] == {"effort": "high"})

    provider, cfg, _protocol, _preset, _rule = route("kimi/k2.7")
    check("kimi/k2.7 使用 Responses", type(provider).__name__ == "OpenAIResponsesProtocol")
    check("kimi/k2.7 映射稳定模型 ID", cfg["model_name"] == "kimi-for-coding")

    provider, cfg, _protocol, preset, _rule = route("kimi/k2.7-fast")
    check("kimi/k2.7-fast 解析到 HighSpeed", preset == "kimi/k2.7-highspeed")
    check("kimi/k2.7-fast 映射官方模型 ID", cfg["model_name"] == "kimi-for-coding-highspeed")

    payload = await _build_payload(
        {"model_name": "k3", "reasoning": {"effort": "high"}},
        "k3",
        [{"role": "user", "content": "hi"}],
        [],
        "auto",
    )
    check("Responses 请求包含 reasoning effort", payload["reasoning"] == {"effort": "high"})
    check("Responses 请求包含 input", payload["input"][0]["type"] == "message")
    print("✅ Kimi 配置测试通过")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
