#!/usr/bin/env python3
"""探测网关模型是否真的支持图像输入（OCR 判据）。

原理：生成一张含 "ZEBRA" 文本 + 橙色圆点的图，要求模型读出该词。纯文本模型不可能
蒙对 OCR 答案；答对即确证收图。用于新增模型/通道时补测 `input_modalities`。

用法：
  python3 scripts/probe-image-input.py                # 测默认清单
  python3 scripts/probe-image-input.py dsv4f oc/dsv4f # 测指定模型
  加 --json 输出机器可读结果

注意：推理模型的 reasoning 会占用 max_tokens，预算给小会使 content 为空而被误判为
不支持——本脚本默认给足 300 tokens。
"""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SOCK = os.environ.get("GATEWAY_SOCK", "/run/llm-gateway.sock")
LOG = os.environ.get("GATEWAY_LOG", str(Path(__file__).resolve().parents[1] / "llm-gateway.log"))
AUTH = os.environ.get("GATEWAY_AUTH", "").strip()
if not AUTH:
    raise SystemExit("GATEWAY_AUTH 未设置（形如 Bearer sk-...）")
MODEL_URL = "http://localhost/v1/chat/completions"

DEFAULT_TARGETS = [
    "dsv4f", "or/dsv4f", "ds/flash",
    "flash", "flash:or", "glm53f", "qwen38f",  # kimi/* 于 2026-11-19 全量停用
    "spark", "auto", "luna", "or/luna", "codex-jyjcx/luna",
    "ling",
]


def make_image_b64() -> str:
    """生成判据图：黑字 ZEBRA + 橙色圆点。优先用 PIL，无 PIL 时用内置 PNG。"""
    try:
        from PIL import Image, ImageDraw
        import io as _io
        img = Image.new("RGB", (240, 100), "white")
        d = ImageDraw.Draw(img)
        d.text((20, 25), "ZEBRA", fill="black")
        d.ellipse([190, 20, 235, 65], fill=(255, 140, 0))
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except ImportError:
        sys.exit("需要 Pillow：uv pip install pillow")


def _log_size() -> int:
    try:
        return os.path.getsize(LOG)
    except OSError:
        return 0


def _log_since(off: int) -> str:
    """读取日志增量：网关会把上游的 4xx 包成不透明的 500，真实原因只在日志里。"""
    try:
        with open(LOG, "rb") as f:
            f.seek(off)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def probe(model: str, b64: str, max_tokens: int = 300):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Read the text written in the attached image and tell me the exact word. Reply with only that word."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
        "stream": False,
        "max_tokens": max_tokens,
    })
    log_off = _log_size()
    try:
        r = subprocess.run(
            ["curl", "-s", "-w", "\n__H__%{http_code}", "--unix-socket", SOCK,
             "--max-time", "150", "-X", "POST", MODEL_URL,
             "-H", "Content-Type: application/json", "-H", "Authorization: " + AUTH,
             "-d", body],
            capture_output=True, text=True, timeout=170)
        out = r.stdout
    except Exception as e:
        return {"model": model, "http": "timeout", "content": "", "verdict": "INCONCLUSIVE", "note": str(e)[:120]}
    m = re.search(r"__H__(\d+)$", out.strip())
    http = m.group(1) if m else "?"
    payload = out.strip()[:m.start()].strip() if m else out
    log_delta = _log_since(log_off)
    content, note = "", ""
    try:
        d = json.loads(payload)
        if "error" in d:
            content = "ERR: " + json.dumps(d["error"], ensure_ascii=False)[:200]
            note = content
        else:
            msg = d["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content:
                note = f"content 为空（keys={sorted(msg.keys())}）；可能是 reasoning 耗尽预算或上游忽略图片"
    except Exception:
        content = payload[:200]
    # HTTP 500 的真实原因在日志里（如 OpenRouter「No endpoints found that support image input」）
    if http != "200" and not note:
        hits = [l.strip() for l in log_delta.splitlines()
                if re.search(r"API error|FailoverError|ClientError|冷却", l)]
        if hits:
            note = " || ".join(hits[-2:])[:200]

    blob = f"{note} {content}"
    up = content.upper()
    if "ZEBRA" in up:
        verdict = "SUPPORTS_IMAGE"
    elif re.search(r"support image input|does not support image|不支持图片|do not support image", blob, re.I):
        verdict = "NO_IMAGE"          # 上游明确拒绝图像
    elif not content:
        verdict = "INCONCLUSIVE"      # 空 content：预算耗尽 / 静默忽略 / 其它故障
    elif re.search(r"quota|exceeded|余额|配额", note, re.I):
        verdict = "INCONCLUSIVE"      # 配额类故障与模态无关
    else:
        verdict = "NO_IMAGE"          # 有回复但没读对 → 未收图
    return {"model": model, "http": http, "content": content[:120], "verdict": verdict, "note": note[:180]}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    targets = args or DEFAULT_TARGETS
    b64 = make_image_b64()
    results = []
    for t in targets:
        r = probe(t, b64)
        results.append(r)
        if not as_json:
            icon = {"SUPPORTS_IMAGE": "✅", "NO_IMAGE": "❌", "NO_IMAGE_OR_ERROR": "❌",
                    "INCONCLUSIVE": "⚠️"}.get(r["verdict"], "?")
            print(f"{icon} {r['model']:24s} [{r['http']:>3s}] {r['verdict']:18s} {r['content'][:70]}")
            if r.get("note"):
                print(f"{'':28s} {r['note'][:150]}")
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
