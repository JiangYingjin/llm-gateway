#!/usr/bin/env python3
"""ModelRouter 路由单测（PROP-083 P1）：验证声明式路由表对代表性模型名的路由结果。

覆盖：命中/未命中、各前缀默认协议与回退通道、rawchat force_channel、
jyjcx preset_model + web_search、simple gemini_fallback、未知前缀兜底。

用法: python3 tests/test_router.py
"""
import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.router import ModelRouter
from gateway.settings import LUNA_MODEL_NAME, MODEL_CONFIGS


def route(model, ws=False, requested_protocol="openai-chat-completions"):
    return ModelRouter(
        model, msgs=[{"role": "user", "content": "hi"}], tools=[], tool_choice="auto",
        prompt="", params={}, web_search=ws, attribution_headers=None,
        affinity_key=lambda: None,
        requested_protocol=requested_protocol,
    ).route()


def check(name, cond, detail=""):
    print(f"{'✅' if cond else '❌'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise SystemExit(f"断言失败: {name}")


# ---- luna：直接候选叶子模型 ----
provider, cfg, pn, preset, _ = route("luna")
check("luna 候选叶子", cfg.get("candidates") == ["codex-jyjcx/luna", "or/luna"],
      f"candidates={cfg.get('candidates')}")
check("luna 默认叶子配置", cfg.get("_leaf_model") in MODEL_CONFIGS["luna"]["candidates"],
      f"preset={preset} leaf={cfg.get('_leaf_model')}")

provider, cfg, pn, preset, _ = route("luna:minimal")
check("GPT-6 Luna legacy minimal 映射为 low",
      cfg.get("model_name", "").endswith(LUNA_MODEL_NAME)
      and cfg.get("reasoning", {}).get("effort") == "low",
      f"model={cfg.get('model_name')} reasoning={cfg.get('reasoning')}")

provider, cfg, pn, preset, _ = route("or/luna:high")
check("OpenRouter GPT-6 Luna 按默认 Chat 请求选择 Chat",
      type(provider).__name__ == "OpenAIChatProtocol"
      and cfg.get("model_name") == "openai/gpt-6-luna"
      and cfg.get("reasoning", {}).get("effort") == "high",
      f"provider={type(provider).__name__} model={cfg.get('model_name')} reasoning={cfg.get('reasoning')}")

provider, cfg, pn, preset, _ = route("or/luna:high", requested_protocol="openai-responses")
check("OpenRouter GPT-6 Luna 走 Responses 并保留工具推理",
      type(provider).__name__ == "OpenAIResponsesProtocol"
      and cfg.get("model_name") == "openai/gpt-6-luna"
      and cfg.get("reasoning", {}).get("effort") == "high",
      f"provider={type(provider).__name__} model={cfg.get('model_name')} reasoning={cfg.get('reasoning')}")

provider, cfg, pn, preset, _ = route("sol:high")
check("sol:high 命中 → openai-responses + rawchat", type(provider).__name__ == "OpenAIResponsesProtocol" and cfg.get("channel") == "rawchat",
      f"provider={type(provider).__name__} channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("flash")
check("flash 命中 → gemini", type(provider).__name__ == "GeminiProtocol", f"provider={type(provider).__name__}")

provider, cfg, pn, preset, _ = route("gemini-flash")
check("gemini-flash 别名链 → CPA Responses 叶子",
      type(provider).__name__ == "OpenAIResponsesProtocol"
      and cfg.get("_leaf_model") == "google-csjiangyj/gemini-3.8-flash:high"
      and cfg.get("model_name") == "gemini-3.8-flash-high"
      and cfg.get("channel") == "cpa",
      f"provider={type(provider).__name__} leaf={cfg.get('_leaf_model')} model={cfg.get('model_name')} channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route(
    "google-csjiangyj/gemini-3.8-flash:high",
    requested_protocol="openai-responses",
)
check("完整 CPA 叶子名 → CPA Responses 通道",
      type(provider).__name__ == "OpenAIResponsesProtocol"
      and cfg.get("_leaf_model") == "google-csjiangyj/gemini-3.8-flash:high"
      and cfg.get("model_name") == "gemini-3.8-flash-high"
      and cfg.get("channel") == "cpa",
      f"provider={type(provider).__name__} leaf={cfg.get('_leaf_model')} model={cfg.get('model_name')} channel={cfg.get('channel')}")

# ---- 前缀命中 ----
provider, cfg, pn, preset, _ = route("ds/flash")
check("ds/flash 命中 → openai-responses + deepseek", type(provider).__name__ == "OpenAIResponsesProtocol" and cfg.get("channel") == "deepseek", f"channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("aicm/terra")
check("aicm/terra 命中 → openai-responses + aicodemirror", type(provider).__name__ == "OpenAIResponsesProtocol" and cfg.get("channel") == "aicodemirror", f"channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("or/dsv4f")
check("or/dsv4f 命中 → openai-chat + openrouter", type(provider).__name__ == "OpenAIChatProtocol" and cfg.get("channel") == "openrouter", f"channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("oc/spark")
check("oc/spark 命中 → openai-responses + opencode", type(provider).__name__ == "OpenAIResponsesProtocol" and cfg.get("channel") == "opencode", f"channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("ark-jiangyj/dsv4f")
check("ark-jiangyj/dsv4f 命中内联", cfg.get("channel") == "ark-jiangyj", f"channel={cfg.get('channel')}")

# ---- 策略路由（candidates）----
provider, cfg, pn, preset, _ = route("ark/dsv4f")
check("ark/dsv4f 策略路由选中叶子", cfg.get("_leaf_model") in MODEL_CONFIGS["ark/dsv4f"]["candidates"] and bool(cfg.get("base_url")), f"leaf={cfg.get('_leaf_model')}")

provider, cfg, pn, preset, _ = route("codex-jyjcx/luna")
check("codex-jyjcx/luna 直连账号叶子",
      cfg.get("_leaf_model") == "codex-jyjcx/luna" and cfg.get("channel") == "codex-jyjcx",
      f"leaf={cfg.get('_leaf_model')} channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("codex-cpa/luna")
check("codex-cpa/luna 使用通用 CPA 通道",
      cfg.get("_leaf_model") == "codex-cpa/luna" and cfg.get("channel") == "cpa",
      f"leaf={cfg.get('_leaf_model')} channel={cfg.get('channel')}")

provider, cfg, pn, preset, _ = route("codex/luna")
check("codex/luna → 普通 Luna 叶子",
      cfg.get("_leaf_model") == "codex-current/luna:medium" and "service_tier" not in cfg,
      f"leaf={cfg.get('_leaf_model')} service_tier={cfg.get('service_tier')}")

provider, cfg, pn, preset, _ = route("codex/luna-fast")
check("codex/luna-fast → Fast 叶子",
      cfg.get("_leaf_model") == "codex-current/luna-fast:medium" and cfg.get("service_tier") == "priority",
      f"leaf={cfg.get('_leaf_model')} service_tier={cfg.get('service_tier')}")

provider, cfg, pn, preset, _ = route("luna-fast")
check("luna-fast 别名 → Fast 叶子",
      cfg.get("_leaf_model") == "codex-current/luna-fast:medium" and cfg.get("service_tier") == "priority",
      f"leaf={cfg.get('_leaf_model')} service_tier={cfg.get('service_tier')}")

provider, cfg, pn, preset, _ = route("luna-fast:high")
check("luna-fast:high → Fast 高推理叶子",
      cfg.get("_leaf_model") == "codex-current/luna-fast:high"
      and cfg.get("service_tier") == "priority"
      and cfg.get("reasoning", {}).get("effort") == "high",
      f"leaf={cfg.get('_leaf_model')} reasoning={cfg.get('reasoning')} service_tier={cfg.get('service_tier')}")

provider, cfg, pn, preset, _ = route("codex/luna-fast:high")
check("codex/luna-fast:high → Fast 高推理叶子",
      cfg.get("_leaf_model") == "codex-current/luna-fast:high"
      and cfg.get("service_tier") == "priority"
      and cfg.get("reasoning", {}).get("effort") == "high",
      f"leaf={cfg.get('_leaf_model')} reasoning={cfg.get('reasoning')} service_tier={cfg.get('service_tier')}")

provider, cfg, pn, preset, _ = route("codex/luna-fast:xhigh")
check("codex/luna-fast:xhigh → GPT-6 Luna Fast xhigh",
      cfg.get("_leaf_model") == "codex-current/luna-fast:xhigh"
      and cfg.get("reasoning", {}).get("effort") == "xhigh"
      and cfg.get("service_tier") == "priority",
      f"leaf={cfg.get('_leaf_model')} reasoning={cfg.get('reasoning')} service_tier={cfg.get('service_tier')}")

# ---- rawchat force_channel / join_key=False ----
provider, cfg, pn, preset, _ = route("rawchat/luna")
check("rawchat/luna 命中 or/luna 且强制 channel=rawchat", cfg.get("channel") == "rawchat" and preset == "or/luna",
      f"channel={cfg.get('channel')} preset={preset}")

provider, cfg, pn, preset, _ = route("rawchat/terra")
check("rawchat/terra 命中 terra 且强制 channel=rawchat", cfg.get("channel") == "rawchat" and cfg.get("model_name") == "gpt-5.6-terra",
      f"channel={cfg.get('channel')} model={cfg.get('model_name')}")

provider, cfg, pn, preset, _ = route("rawchat/xxx")
check("rawchat/xxx 未命中 → 回退 openai-responses", type(provider).__name__ == "OpenAIResponsesProtocol" and cfg.get("model_name") == "xxx",
      f"model={cfg.get('model_name')}")

# ---- simple：未知前缀兜底 / gemini 探测 ----
provider, cfg, pn, preset, _ = route("foo/bar")
check("foo/bar 未知前缀 → openai-chat 兜底", type(provider).__name__ == "OpenAIChatProtocol" and cfg.get("model_name") == "foo/bar", f"model={cfg.get('model_name')}")

provider, cfg, pn, preset, _ = route("gemini-flash-x")
check("gemini-* 无命中 → GeminiProtocol 探测", type(provider).__name__ == "GeminiProtocol", f"provider={type(provider).__name__}")

# ---- jyjcx：preset_model + web_search ----
provider, cfg, pn, preset, _ = route("jyj.cx/flash")
check("jyj.cx/flash → gemini", type(provider).__name__ == "GeminiProtocol", f"provider={type(provider).__name__}")

provider, cfg, pn, preset, _ = route("jyj.cx/unknown", ws=True)
check("jyj.cx/unknown ws → preset flash gemini", type(provider).__name__ == "GeminiProtocol" and preset == "flash", f"provider={type(provider).__name__} preset={preset}")

# ---- 兜底 protocol 值 ----
provider, cfg, pn, preset, _ = route("ds/nonexist")
check("ds/nonexist 未命中 → 回退 openai-responses", type(provider).__name__ == "OpenAIResponsesProtocol", f"provider={type(provider).__name__}")

provider, cfg, pn, preset, _ = route("or/nonexist")
check("or/nonexist 未命中 → 回退 openai-chat", type(provider).__name__ == "OpenAIChatProtocol", f"provider={type(provider).__name__}")

print("\n✅ 全部路由断言通过")
