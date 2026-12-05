#!/usr/bin/env python3
"""response.incomplete 终态语义回归（不再误判为错误）。

背景：`response.incomplete` 是 Responses 规范里的**正常终态**（生成提前停止，常见
max_output_tokens 截断；推理模型预算被 reasoning 吃光时尤其常见），不是错误。
曾经把它当错误 → 丢弃已产出内容/用量 + 触发无谓 failover（重复计费、更长延迟）。

用法: python3 tests/test_incomplete_terminal.py
"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.openai_responses import _sse_error_message, _incomplete_reason

FAILED = []


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def sse(typ, *, response=None, error=None):
    chunk = {"type": typ}
    if response is not None:
        chunk["response"] = response
    if error is not None:
        chunk["error"] = error
    return chunk


print("=== response.incomplete 不是错误 ===")
check("incomplete（无 error 字段）→ 不报错",
      _sse_error_message(sse("response.incomplete", response={"status": "incomplete"})) is None)
check("incomplete + max_output_tokens → 不报错",
      _sse_error_message(sse("response.incomplete", response={
          "status": "incomplete",
          "incomplete_details": {"reason": "max_output_tokens"}})) is None)
check("status=incomplete 但 type 缺省 → 不报错",
      _sse_error_message(sse("", response={"status": "incomplete"})) is None)

print("\n=== 真错误仍必须报错 ===")
check("response.failed → 报错并带原因",
      _sse_error_message(sse("response.failed", response={
          "status": "failed", "error": {"message": "boom"}})) == "boom")
check("status=failed → 报错",
      _sse_error_message(sse("", response={"status": "failed", "error": {"message": "bad"}})) == "bad")
check("type=error → 报错",
      _sse_error_message(sse("error", error={"message": "stream broken"})) == "stream broken")
check("response.cancelled → 报错",
      _sse_error_message(sse("response.cancelled", response={"status": "cancelled"})) is not None)
check("response.error（终态无 message）→ 仍报错",
      _sse_error_message(sse("response.error", response={})) is not None)
check("proxy.upstream_error → 报错",
      _sse_error_message({"type": "proxy.upstream_error", "message": "proxy down",
                          "upstream_body": "raw"}) == "proxy down: raw")

print("\n=== 停止原因提取 ===")
check("incomplete_details.reason 可读",
      _incomplete_reason(sse("response.incomplete", response={
          "incomplete_details": {"reason": "content_filter"}})) == "content_filter")
check("缺 incomplete_details → 空串（不抛异常）",
      _incomplete_reason(sse("response.incomplete", response={})) == "")

print("\n=== 正常完成不受影响 ===")
check("response.completed → 不报错",
      _sse_error_message(sse("response.completed", response={"status": "completed"})) is None)

print()
if FAILED:
    print(f"❌ {len(FAILED)} 项失败: {FAILED}")
    raise SystemExit(1)
print("🎉 全部通过")
