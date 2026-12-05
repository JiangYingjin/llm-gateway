#!/usr/bin/env python3
"""原生 Responses 透传的 reasoning 回传兜底（responses_reasoning_echo）。

对应 docs/deepseek-reasoning-text-400-troubleshooting.md：
DeepSeek 原生 Responses 在 thinking 模式下要求**每个带 function_call 的助手轮次**
都回传非空 reasoning_text，缺失即 400。该兜底只作用于原生透传路径；
chat / 兼容层由 build_responses_input / build_openai_compatible_messages 负责。
"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import reasoning_echo_gaps, responses_reasoning_echo  # noqa: E402


def _turn(i, *, reasoning=None, text=None):
    """构造一轮 assistant 工具调用：可选 reasoning + 可选 assistant 文本。"""
    out = []
    if reasoning is not None:
        out.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": reasoning}]})
    if text is not None:
        out.append({"role": "assistant", "content": [{"type": "output_text", "text": text}]})
    out.append({"type": "function_call", "call_id": f"call_{i}", "name": "echo",
                "arguments": '{"v": %d}' % i})
    out.append({"type": "function_call_output", "call_id": f"call_{i}", "output": str(i)})
    return out


def _reasoning_items(items):
    return [x for x in items if isinstance(x, dict) and x.get("type") == "reasoning"]


def _reasoning_text(item):
    for part in item.get("content") or []:
        if isinstance(part, dict) and part.get("type") == "reasoning_text":
            return part.get("text")
    return None


def test_injects_for_every_tool_turn():
    """逐轮补：3 轮工具循环里每一轮都必须有 reasoning（只补一处仍会 400）。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "连续回显"}]}]
    for i in (1, 2, 3):
        items += _turn(i)
    out = responses_reasoning_echo(items, thinking=True)
    rs = _reasoning_items(out)
    assert len(rs) == 3, f"应逐轮补 3 个 reasoning，实际 {len(rs)}"
    assert all(_reasoning_text(r) for r in rs), "占位文本必须非空（空串仍 400）"


def test_placeholder_is_inside_its_own_turn():
    """占位必须落在所属轮次的首位，不能跑到 user 前面或跨轮堆积。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1) + _turn(2)
    out = responses_reasoning_echo(items, thinking=True)
    types = [x.get("type") or ("msg:" + str(x.get("role"))) for x in out]
    assert types[0] == "msg:user", types
    # 每轮结构：reasoning, function_call, function_call_output
    assert types[1:4] == ["reasoning", "function_call", "function_call_output"], types[:4]
    assert types[4:7] == ["reasoning", "function_call", "function_call_output"], types[4:7]


def test_keeps_existing_non_empty_reasoning():
    """已有非空 reasoning 原样保留，不覆盖成占位。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1, reasoning="真正的思考内容")
    out = responses_reasoning_echo(items, thinking=True)
    rs = _reasoning_items(out)
    assert len(rs) == 1
    assert _reasoning_text(rs[0]) == "真正的思考内容"


def test_fills_empty_reasoning_content():
    """已有 reasoning 但 content 为空 → 补占位（空壳同样会 400）。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1, reasoning="")
    out = responses_reasoning_echo(items, thinking=True)
    rs = _reasoning_items(out)
    assert len(rs) == 1
    # 占位是单个空格：DeepSeek 实测「空串仍 400、空格通过」，故此处断言「非空串」而非 strip 后非空
    assert _reasoning_text(rs[0]) == " ", "空 reasoning 应被补成空格占位"


def test_summary_only_is_promoted_to_reasoning_text():
    """只有 summary、没有 content 的 reasoning item → 提升为 reasoning_text。

    DeepSeek 只认 content[].reasoning_text；只给 summary 仍 400（实测）。
    """
    items = [
        {"role": "user", "content": [{"type": "input_text", "text": "go"}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "摘要思考"}]},
        {"type": "function_call", "call_id": "call_1", "name": "echo", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "1"},
    ]
    out = responses_reasoning_echo(items, thinking=True)
    rs = _reasoning_items(out)
    assert len(rs) == 1
    assert _reasoning_text(rs[0]) == "摘要思考", "summary 文本应提升为 reasoning_text"


def test_parallel_calls_share_one_reasoning():
    """同一轮多个并行 function_call 只补一个 reasoning。"""
    items = [
        {"role": "user", "content": [{"type": "input_text", "text": "go"}]},
        {"type": "function_call", "call_id": "a", "name": "echo", "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "echo", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "1"},
        {"type": "function_call_output", "call_id": "b", "output": "2"},
    ]
    out = responses_reasoning_echo(items, thinking=True)
    assert len(_reasoning_items(out)) == 1


def test_no_echo_when_thinking_disabled():
    """effort=none 不触发校验 → 不应注入任何 item。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1)
    out = responses_reasoning_echo(items, thinking=False)
    assert out is items, "关闭思考应原样返回同一对象"
    assert not _reasoning_items(out)


def test_no_tool_calls_means_no_injection():
    """纯问答（无 function_call）不注入，DeepSeek 只校验工具循环。"""
    items = [
        {"role": "user", "content": [{"type": "input_text", "text": "2+3?"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "5"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "继续"}]},
    ]
    out = responses_reasoning_echo(items, thinking=True)
    assert not _reasoning_items(out)


def test_idempotent():
    """重复调用不重复注入（幂等）。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1) + _turn(2)
    once = responses_reasoning_echo(items, thinking=True)
    twice = responses_reasoning_echo(once, thinking=True)
    assert once is not items, "首次应有修改"
    assert twice == once, "二次调用应无变化"


def test_handles_empty_and_non_list():
    assert responses_reasoning_echo([], thinking=True) == []
    assert responses_reasoning_echo(None, thinking=True) is None


def test_gaps_counts_missing_turns():
    """gaps 用于诊断留痕：统计待补轮次数。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1) + _turn(2)
    assert reasoning_echo_gaps(items) == 2


def test_gaps_zero_after_patch():
    """修补后必须归零——否则空格占位会被反复当成缺失（日志噪声 + 破坏幂等）。"""
    items = [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    items += _turn(1) + _turn(2)
    patched = responses_reasoning_echo(items, thinking=True)
    assert reasoning_echo_gaps(patched) == 0


def test_gaps_zero_for_plain_chat():
    """纯问答没有工具轮次，不应报缺口。"""
    assert reasoning_echo_gaps([{"role": "user", "content": "hi"}]) == 0


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{'全部通过' if not failures else str(failures) + ' 项失败'}")
    sys.exit(1 if failures else 0)
