#!/usr/bin/env python3
"""ark/flash 生产环境场景验证集 —— 经 llm 网关 8002 逐项测试。"""
import json, re, time, subprocess, sys, os
import requests

if "pytest" in sys.modules and os.environ.get("RUN_PROD_SMOKE") != "1":
    import pytest
    pytest.skip("生产 smoke test 需显式设置 RUN_PROD_SMOKE=1", allow_module_level=True)

BASE = os.environ.get("GW_BASE", "http://127.0.0.1:8002/v1/chat/completions")
AUTH = {"Authorization": "Bearer sk-jiangyj", "Content-Type": "application/json"}
MODEL = "ark/flash"

results = []

def chat(messages, stream=False, tools=None, tool_choice=None, max_tokens=None, timeout=180):
    body = {"model": MODEL, "messages": messages, "stream": stream}
    if tools: body["tools"] = tools
    if tool_choice: body["tool_choice"] = tool_choice
    if max_tokens: body["max_tokens"] = max_tokens
    r = requests.post(BASE, headers=AUTH, json=body, timeout=timeout)
    return r

def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {('— ' + detail) if detail else ''}")

def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)\n```", text, re.S)
    if m:
        return m.group(1)
    m2 = re.search(r"(def even_sorted.*)$", text, re.S)
    return m2.group(1) if m2 else None

# 1. 基础中文问答（非流式）
r = chat([{"role": "user", "content": "中国的首都是哪里？一句话回答。"}], stream=False)
d = r.json()["choices"][0]["message"]["content"]
check("基础中文问答", r.status_code == 200 and "北京" in d, f"{r.status_code} | {d[:40]}")

# 2. 流式对话
r = chat([{"role": "user", "content": "从 1 数到 5，用逗号分隔。"}], stream=True)
s = "\n".join(line for line in r.iter_lines(decode_unicode=True) if line)
content = "".join(re.findall(r'"content": "((?:[^"\\]|\\.)*)"', s))
check("流式对话", r.status_code == 200 and "[DONE]" in s and "1" in content and "5" in content, f"len={len(content)} | 含DONE={'[DONE]' in s}")

# 3. 结构化 JSON 输出
r = chat([{"role": "user", "content": "返回一个 JSON，包含字段 name(你的名字)、version(版本号字符串)、supported(布尔值 true)。只输出 JSON。"}], stream=False)
d = r.json()["choices"][0]["message"]["content"]
try:
    js = json.loads(re.search(r"\{.*\}", d, re.S).group(0))
    ok = all(k in js for k in ("name", "version", "supported")) and js["supported"] is True
    check("结构化 JSON 输出", ok, f"parsed={list(js.keys())}")
except Exception as e:
    check("结构化 JSON 输出", False, f"parse error: {e}")

# 4. 代码生成 + 本地执行验证
r = chat([{"role": "user", "content": "写 Python 函数 even_sorted(lst)：输入整数列表，返回其中偶数按升序排列。给出完整可运行代码，无多余解释。"}], stream=False)
code = extract_code(r.json()["choices"][0]["message"]["content"])
ok = False; out = ""
if code:
    try:
        out = subprocess.run([sys.executable, "-c", code + "\nprint(even_sorted([3,1,4,2,5,6]))"],
                             capture_output=True, text=True, timeout=20)
        ok = out.returncode == 0 and "[2, 4, 6]" in out.stdout
    except Exception as e:
        out = str(e)
check("代码生成并执行验证", ok, f"stdout={out.stdout.strip() if hasattr(out,'stdout') else out}")

# 5. 数学推理
r = chat([{"role": "user", "content": "计算 23×47，只输出结果数字。"}], stream=False)
d = r.json()["choices"][0]["message"]["content"]
check("数学推理", "1081" in d, f"got={d[:30]}")

# 6. 逻辑推理
r = chat([{"role": "user", "content": "苹果比香蕉贵，香蕉比橙子贵。谁最便宜？只回答水果名。"}], stream=False)
d = r.json()["choices"][0]["message"]["content"]
check("逻辑推理", "橙子" in d, f"got={d[:30]}")

# 7. 多轮上下文保持
r1 = chat([{"role": "user", "content": "记住：我的秘密数字是 42。"}], stream=False)
r2 = chat([{"role": "user", "content": "我的秘密数字是什么？只回答数字。"},
           {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]},
           {"role": "user", "content": "重复一遍我的秘密数字。"}], stream=False)
d2 = r2.json()["choices"][0]["message"]["content"]
check("多轮上下文保持", "42" in d2, f"got={d2[:30]}")

# 8. 工具调用（function calling）
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = chat([{"role": "user", "content": "北京今天天气怎么样？请调用工具查询。"}], tools=tools, tool_choice="auto", stream=False)
d = r.json()["choices"][0]["message"]
tc = d.get("tool_calls") or []
ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and "北京" in tc[0]["function"]["arguments"]
check("工具调用 function calling", ok, f"tool_calls={len(tc)} | fn={tc[0]['function']['name'] if tc else None}")

# 9. 长文本生成（max_tokens 覆盖）
r = chat([{"role": "user", "content": "写一篇约 300 字介绍人工智能的短文。"}], stream=False, max_tokens=1024)
d = r.json()["choices"][0]["message"]["content"]
check("长文本生成", r.status_code == 200 and len(d) >= 100, f"len={len(d)}")

# 10. 稳定性：连续 6 次
lats = []
fail = 0
for i in range(6):
    t0 = time.time()
    try:
        r = chat([{"role": "user", "content": "回复：ok"}], stream=False)
        content = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else ""
        ok = r.status_code == 200 and content.strip() != ""
        if not ok: fail += 1
        lats.append(round(time.time() - t0, 1))
    except Exception as e:
        fail += 1; lats.append(-1)
check("连续 6 次稳定性", fail == 0, f"fail={fail} | latencies={lats}s")

print("\n===== 汇总 =====")
passed = sum(1 for _, ok, _ in results if ok)
print(f"通过 {passed}/{len(results)}")
sys.exit(0 if passed == len(results) else 1)
