import os
import urllib3
from ._env import ARK_API_KEY, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, CLASH_PROXY_URL
from ._env import GEMINI_API_KEY

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ["HTTP_PROXY"] = CLASH_PROXY_URL
os.environ["HTTPS_PROXY"] = CLASH_PROXY_URL
os.environ["PYTHONHTTPSVERIFY"] = "0"

DEBUG = False
CHAT_COMPLETIONS_DEBUG = False
CHAT_COMPLETIONS_LOG_MONGO = True
CHAT_RAW_STREAM_LOG_MONGO = True
USD_TO_CNY_EXCHANGE_RATE = 7.1


def _pricing_flash(in_toks, out_toks, cache_read_toks=0):
    input_toks = in_toks - cache_read_toks
    p, c, cache_p = 0.50 / 1e6, 3.0 / 1e6, 0.05 / 1e6
    return {"total_usd": p * input_toks + c * out_toks + cache_p * cache_read_toks,
            "input_usd": p * input_toks, "completion_usd": c * out_toks, "cache_read_usd": cache_p * cache_read_toks}


def _pricing_pro(in_toks, out_toks, cache_read_toks=0):
    input_toks = in_toks - cache_read_toks
    if in_toks <= 200e3:
        p, c, cache_p = 2 / 1e6, 12 / 1e6, 0.20 / 1e6
    else:
        p, c, cache_p = 4 / 1e6, 18 / 1e6, 0.40 / 1e6
    return {"total_usd": p * input_toks + c * out_toks + cache_p * cache_read_toks,
            "input_usd": p * input_toks, "completion_usd": c * out_toks, "cache_read_usd": cache_p * cache_read_toks}


def _pricing_lite(in_toks, out_toks, cache_read_toks=0):
    input_toks = in_toks - cache_read_toks
    p, c, cache_p = 0.10 / 1e6, 0.40 / 1e6, 0.01 / 1e6
    return {"total_usd": p * input_toks + c * out_toks + cache_p * cache_read_toks,
            "input_usd": p * input_toks, "completion_usd": c * out_toks, "cache_read_usd": cache_p * cache_read_toks}


def _pricing_lite_preview(in_toks, out_toks, cache_read_toks=0):
    input_toks = in_toks - cache_read_toks
    p, c, cache_p = 0.25 / 1e6, 1.50 / 1e6, 0.025 / 1e6
    return {"total_usd": p * input_toks + c * out_toks + cache_p * cache_read_toks,
            "input_usd": p * input_toks, "completion_usd": c * out_toks, "cache_read_usd": cache_p * cache_read_toks}


def _pricing_seed_lite(in_toks, out_toks, cache_read_toks=0):
    input_toks = in_toks - cache_read_toks
    cny = USD_TO_CNY_EXCHANGE_RATE
    if in_toks <= 32e3:
        p_cny, c_cny = 0.6 / 1e6, 3.6 / 1e6
    elif in_toks <= 128e3:
        p_cny, c_cny = 0.9 / 1e6, 5.4 / 1e6
    else:
        p_cny, c_cny = 1.8 / 1e6, 10.8 / 1e6
    p_usd = p_cny / cny
    return {"total_usd": p_usd * input_toks + (c_cny / cny) * out_toks,
            "input_usd": p_usd * input_toks, "completion_usd": (c_cny / cny) * out_toks, "cache_read_usd": 0.0}


MODEL_ALIASES = {
    "kilo": "dsv4-flash", "dsv4f": "dsv4-flash", "dsv4p": "dsv4-pro",
    "nano-banano": "gemini-flash-image", "nano-banano-2": "gemini-flash-image-2",
}


def resolve_alias(key: str, depth: int = 0, max_depth: int = 10) -> str:
    while key in MODEL_ALIASES and depth < max_depth:
        key = MODEL_ALIASES[key]; depth += 1
    return key


MODEL_CONFIGS = {
    "fast": {"model_name": "x-ai/grok-4-fast", "reasoning": {"enabled": False}, "provider": "openrouter"},
    "fast-think": {"model_name": "x-ai/grok-4-fast", "reasoning": {"enabled": True}, "provider": "openrouter"},
    "flash": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": False}, "provider": "gemini", "pricing": _pricing_flash},
    "think": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": True}, "provider": "gemini", "pricing": _pricing_flash},
    "pro": {"model_name": "gemini-3.1-pro-preview", "provider": "gemini", "reasoning": {"enabled": True}, "pricing": _pricing_pro},
    "lite": {"model_name": "gemini-flash-lite-latest", "provider": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite},
    "seed-lite": {"model_name": "doubao-seed-2-0-lite-260215", "provider": "ark", "max_output_tokens": 32000, "thinking": {"type": "disabled"}, "pricing": _pricing_seed_lite},
    "seed-think": {"model_name": "doubao-seed-2-0-lite-260215", "provider": "ark", "max_output_tokens": 32000, "pricing": _pricing_seed_lite},
    "pro:or": {"model_name": "google/gemini-3.1-pro-preview", "provider": "openrouter", "reasoning": {"enabled": True}},
    "flash:or": {"model_name": "google/gemini-3-flash-preview", "provider": "openrouter", "reasoning": {"enabled": False}},
    "think:or": {"model_name": "google/gemini-3-flash-preview", "provider": "openrouter", "reasoning": {"enabled": True}},
    "lite:or": {"model_name": "google/gemini-2.5-flash-lite", "provider": "openrouter", "reasoning": {"enabled": False}},
    "lite-preview": {"model_name": "gemini-3.1-flash-lite", "provider": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite_preview},
    "lite-preview:or": {"model_name": "google/gemini-3.1-flash-lite", "provider": "openrouter", "reasoning": {"enabled": False}},
    "codex": {"model_name": "openai/gpt-5.3-codex", "provider": "openrouter", "reasoning": {"enabled": True}},
    "auto": {"model_name": "openrouter/auto", "provider": "openrouter", "reasoning": {"enabled": True}},
    "dsv4-flash": {"model_name": "deepseek/deepseek-v4-flash", "provider": "openrouter", "reasoning": {"enabled": True}, "extra_body": {"provider": {"only": ["deepseek"]}}},
    "dsv4-pro": {"model_name": "deepseek/deepseek-v4-pro", "provider": "openrouter", "reasoning": {"enabled": True}, "extra_body": {"provider": {"only": ["deepseek"]}}},
    "flux-klein": {"openrouter_model_name": "black-forest-labs/flux.2-klein-4b", "provider": "openrouter", "reasoning": {"enabled": False}},
    "flux-pro": {"openrouter_model_name": "black-forest-labs/flux.2-pro", "provider": "openrouter", "reasoning": {"enabled": False}},
    "seedream": {"openrouter_model_name": "bytedance-seed/seedream-4.5", "provider": "openrouter", "reasoning": {"enabled": False}},
    "gemini-flash-image": {"openrouter_model_name": "google/gemini-2.5-flash-image", "provider": "openrouter", "reasoning": {"enabled": False}},
    "gemini-flash-image-2": {"openrouter_model_name": "google/gemini-3.1-flash-image-preview", "provider": "openrouter", "reasoning": {"enabled": False}},
}

ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
OPENROUTER_REFERER = "https://jyj.cx"
OPENROUTER_TITLE = "JYJ.cx"
VERTEXAI_CONFIG = {"vertexai": True, "project": "default-6871f", "location": "global"}

_DEFAULT_MEM0_BASE = os.path.expanduser("~/.local/share/mem0")
MEM0_BASE = os.environ.get("MEM0_DIR", _DEFAULT_MEM0_BASE)
MEM0_VECTOR_PATH = os.path.join(MEM0_BASE, "qdrant")
MEM0_LLM_MODEL = "google/gemini-2.5-flash-lite"
MEM0_EMBEDDER_MODEL = "openai/text-embedding-3-small"
MEM0_SEARCH_LIMIT = 5
MEM0_CONTEXT_TEMPLATE = """# 用户画像（仅作背景，勿让回答围绕用户展开）
以下信息仅供在必要时理解用户语境。回答时必须以「对当前问题的专业、详细论述」为主干，不要贴满个人标签，不要令回答变成对用户的介绍；若与当前对话冲突则以当前对话为准。

<user_memory>
{memories}
</user_memory>
"""
MEM0_MAX_RETRIES = 3
MEM0_RETRY_BACKOFF_BASE = 1.0
