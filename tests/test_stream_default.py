#!/usr/bin/env python3
"""验证 Chat Completions 的下游流式默认值。

上游 provider 始终可以使用 SSE；这里仅验证网关边界在未声明 stream 时选择
非流式 JSON，且显式 stream=true/false 仍按请求执行。
"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.chat import ChatCompletions


def check(name, condition):
    if not condition:
        raise SystemExit(f"断言失败: {name}")
    print(f"✅ {name}")


def make(data):
    request = ChatCompletions.__new__(ChatCompletions)
    request.data = data
    request._apply_data()
    return request


def main():
    check("未声明 stream 默认非流式", make({"model": "flash"}).stream is False)
    check("显式 stream=false 保持非流式", make({"model": "flash", "stream": False}).stream is False)
    check("显式 stream=true 仍为流式", make({"model": "flash", "stream": True}).stream is True)
    print("\n✅ Chat Completions 下游 stream 默认值全部通过")


if __name__ == "__main__":
    main()
