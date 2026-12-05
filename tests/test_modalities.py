#!/usr/bin/env python3
"""输入模态能力与候选过滤单测。

覆盖：
1. 叶子模态声明（依据 docs/image-input-capabilities.md 的实测/权威结论）
2. 路由模型的并集语义（dsv4f 含图像；ark/dsv4f 仅文本）
3. 别名解析后的模态（main→dsf）
4. filter_candidates_by_input：过滤 + 空集回退
5. messages_include_image：image_url / input_image / 工具输出内嵌图
6. /v1/models 条目的 OpenAI catalog 风格字段
7. 端到端：含图请求经 dsv4f 绝不落到纯文本 ark 叶子

用法: python3 tests/test_modalities.py
"""
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.settings import (
    MODEL_CONFIGS, input_modalities_of, output_modalities_of, supports_image_input,
)
from gateway.router import ModelRouter, filter_candidates_by_input
from gateway.messages import messages_include_image
from gateway import _model_entry

FAILED = []


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


TEXT_ONLY_MODELS = [
    "ling",
]
IMAGE_MODELS = [
    "or/dsv4f", "ds/flash",                      # DeepSeek V4.1 Flash 多模态
    "flash", "think", "lite", "lite-preview", "flash:or", "lite:or", "lite-preview:or",
    # 2026-11-19 全量停用 kimi：模型已从网关移除。
    # "kimi/k3", "kimi/k3-256k", "kimi/k2.8", "kimi/k2.8-highspeed",
    "glm53f", "qwen38f", "spark", "main",
    "luna", "or/luna", "codex-jyjcx/luna", "codex-cpa/luna",
    "terra", "terra-fast", "codex-jyjcx/terra", "codex/terra-fast",
]


def main() -> None:
    print("=== 1. 叶子/模型模态声明 ===")
    for m in TEXT_ONLY_MODELS:
        check(f"{m} 为纯文本", input_modalities_of(m) == ["text"], f"-> {input_modalities_of(m)}")
    for m in IMAGE_MODELS:
        check(f"{m} 支持图像输入", supports_image_input(m), f"-> {input_modalities_of(m)}")

    print("\n=== 2. 路由模型并集语义 ===")
    check("dsv4f 取候选并集 → 含 image", input_modalities_of("dsv4f") == ["text", "image"],
          f"-> {input_modalities_of('dsv4f')}")
    check("dsv4f:none 同样含 image", supports_image_input("dsv4f:none"))
    check("luna 含 image", supports_image_input("luna"))

    print("\n=== 3. 别名解析后的模态 ===")
    check("main(=dsf) 支持图像", supports_image_input("main"))

    print("\n=== 4. filter_candidates_by_input ===")
    d4 = MODEL_CONFIGS["dsv4f"]["candidates"]
    kept = filter_candidates_by_input(d4, "image")
    check("含图时只保留支持图像的叶子", all(supports_image_input(c) for c in kept), f"-> {kept}")
    check("含图时保留 OR 端点与官方通道",
          any(c.startswith("or-") for c in kept) and "ds/flash" in kept, f"-> {kept}")
    check("不要求模态时原样返回", filter_candidates_by_input(d4, None) == d4)
    check("无候选可满足时回退原列表（宁可上游报错也不空）",
          filter_candidates_by_input(["ling"], "image") == ["ling"])

    print("\n=== 5. messages_include_image ===")
    check("纯文本消息 → False",
          not messages_include_image([{"role": "user", "content": "hi"}]))
    check("image_url 内容块 → True",
          messages_include_image([{"role": "user", "content": [
              {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]))
    check("input_image 内容块 → True",
          messages_include_image([{"role": "user", "content": [
              {"type": "input_image", "image_url": "http://x/y.png"}]}]))
    check("工具输出内嵌图 → True",
          messages_include_image([{"role": "tool", "content": "ok", "output": [
              {"type": "input_image", "file_id": "f_1"}]}]))
    check("空 image_url 不算 → False",
          not messages_include_image([{"role": "user", "content": [
              {"type": "image_url", "image_url": {"url": ""}}]}]))

    print("\n=== 6. /v1/models 条目字段 ===")
    e = _model_entry("dsv4f")
    check("含 input_modalities", e["input_modalities"] == ["text", "image"])
    check("含 output_modalities", e["output_modalities"] == ["text"])
    check("含 architecture.modality（OpenRouter 风格）",
          e["architecture"]["modality"] == "text+image->text", e["architecture"]["modality"])
    ei = _model_entry("flux-pro")
    check("图像生成模型输出含 image", ei["output_modalities"] == ["text", "image"])


    def route_with_image(model, extra_msgs=None):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "read this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
        if extra_msgs:
            msgs = extra_msgs + msgs
        return ModelRouter(
            model, msgs=msgs, tools=[], tool_choice="auto", prompt="read this", params={},
            web_search=False, attribution_headers=None, affinity_key=lambda: None,
            require_input="image" if messages_include_image(msgs) else None,
        ).route()


    print("\n=== 7. 端到端：含图请求的候选集合 ===")
    _p, cfg, _pn, _preset, _rule = route_with_image("dsv4f")
    cands = cfg.get("candidates") or []
    check("dsv4f 含图时候选全部支持图像", all(supports_image_input(c) for c in cands), f"-> {cands}")
    check("dsv4f 含图时命中叶子支持图像",
          "image" in input_modalities_of(cfg.get("_leaf_model") or ""), f"leaf={cfg.get('_leaf_model')}")

    _p2, cfg2, _pn2, _ps2, _r2 = ModelRouter(
        "dsv4f", msgs=[{"role": "user", "content": "hi"}], tools=[], tool_choice="auto",
        prompt="hi", params={}, web_search=False, attribution_headers=None,
        affinity_key=lambda: None, require_input=None,
    ).route()
    check("纯文本请求候选与配置一致",
          (cfg2.get("candidates") or []) == MODEL_CONFIGS["dsv4f"]["candidates"],
          f"-> {cfg2.get('candidates')}")

    print()
    if FAILED:
        print(f"❌ {len(FAILED)} 项失败: {FAILED}")
        raise SystemExit(1)
    print("🎉 全部通过")


if __name__ == "__main__":
    main()
