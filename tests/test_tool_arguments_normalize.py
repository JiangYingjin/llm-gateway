#!/usr/bin/env python3
"""验证 2026-09-14 修复：tool_call arguments 归一化为合法 JSON 对象字符串。

背景：历史中混入非对象 JSON（整数/数组/裸串）或流式碎裂残留（如 `head`）时，
方舟上游 `json.loads` 后对 int 调 `.items()` →
`'int' object has no attribute 'items'`；Responses 侧报 missing input.arguments。
统一兜底为 `{}`（合法 JSON 对象保留原样）。

用法: python3 test_tool_arguments_normalize.py
"""

import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.messages import _normalize_tool_arguments, _tool_call_to_openai  # noqa: E402

CASES = [
    ({"cmd": "ls"}, '{"cmd": "ls"}'),
    ("", "{}"),
    ("   ", "{}"),
    ("2", "{}"),
    ("30", "{}"),
    ("[1,2]", "{}"),
    ('"head"', "{}"),
    ("head", "{}"),
    ('{"cmd":"ls"}', '{"cmd":"ls"}'),
    ("{}", "{}"),
    (None, "{}"),
    (2, "{}"),
    ([1, 2], "{}"),
]


def test_normalize():
    for raw, expect in CASES:
        got = _normalize_tool_arguments(raw)
        assert got == expect, f"raw={raw!r} expect={expect!r} got={got!r}"
        json.loads(got)  # 必须是合法 JSON


def test_tool_call_to_openai_uses_normalized():
    tc = {"id": "call_a", "type": "function",
          "function": {"name": "exec_command", "arguments": "2"}}
    out = _tool_call_to_openai(tc)
    assert out["function"]["arguments"] == "{}", out
    tc2 = {"id": "call_b", "type": "function",
           "function": {"name": "exec_command", "arguments": '{"cmd":"ls"}'}}
    assert _tool_call_to_openai(tc2)["function"]["arguments"] == '{"cmd":"ls"}'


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
