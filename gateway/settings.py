import os
import time
import urllib3
from .secrets import ARK_JIANGYJ_API_KEY, ARK_FEISHU_API_KEY, ARK_DOUBAO_API_KEY, ZDHT_API_KEY, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, CLASH_PROXY_URL, GEMINI_API_KEY, DEEPSEEK_API_KEY, OPENCODE_API_KEY

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ["HTTP_PROXY"] = CLASH_PROXY_URL
os.environ["HTTPS_PROXY"] = CLASH_PROXY_URL
os.environ["PYTHONHTTPSVERIFY"] = "0"

DEBUG = False
CHAT_COMPLETIONS_DEBUG = False
CHAT_COMPLETIONS_LOG_MONGO = True
CHAT_RAW_STREAM_LOG_MONGO = True
USD_TO_CNY_EXCHANGE_RATE = 6.7363

ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
ARK_CODING_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
ARK_AGENT_BASE_URL = "https://ark.cn-beijing.volces.com/api/plan/v3"
OPENCODE_BASE_URL = "https://opencode.ai/zen/go/v1"
OPENROUTER_REFERER = "https://jyj.cx"
OPENROUTER_TITLE = "JYJ.cx"
VERTEXAI_CONFIG = {"vertexai": True, "project": "default-6871f", "location": "global"}

# 上游注册表（PROP-010）：一个模型名可引用一个或多个上游（候选列表）。
# 策略路由模型（dsv4f）引用候选列表，由路由按优先级/健康选择（PROP-020/030/060）。
# cost_level/time_windows 基于真实每亿成本（PROP-060，见 docs/llm/volcengine-agent-plan-afp.md、opencode-go.md）：
#   公司 ark ¥0（免费）> oc 闲时 ¥2.90 > 方舟 Medium 折扣 ¥4.60 > oc 高峰 ¥5.80 > openrouter ¥14.45（储值已付）> 官方 ¥14.45
#   原则：便宜的永远优先；openrouter 虽学校储值已付（边际低），但额度有限要省着用，只略优于同价的官方。

# 「一切皆模型」（docs/llm-gateway/philosophy-everything-is-a-model.md）的日志落地映射：
# 路由机制内部仍以通道名（CHANNELS key）做选择/健康/成本——状态物理上属于通道；
# 对外日志则用「叶子模型名」（MODEL_CONFIGS 里的内联模型 key）表达，例：通道 opencode → 叶子 oc/dsv4f。
# 本映射供 resolve_leaf_model 使用：把实际路由到的通道名翻译成叶子模型名，写入 llm_usage_logs.leaf_model。
# opencode-go 为旧通道名（PROP-070 改名 opencode），保留映射兼容历史日志。
UPSTREAM_TO_LEAF: dict[str, str] = {
    "opencode": "oc/dsv4f",
    "opencode-go": "oc/dsv4f",
    "openrouter": "or/dsv4f",
    "deepseek": "ds/flash",
    "ark-jiangyj": "ark-jiangyj/dsv4f",
    "ark-feishu": "ark-feishu/dsv4f",
    "ark-doubao": "ark-doubao/dsv4f",
    "ark-zdht": "ark-zdht/dsv4f",
}

# 会话亲和（PROP-020）
AFFINITY_TTL = 3600              # 亲和有效期（秒）
AFFINITY_ENABLED = True
AFFINITY_CACHE_PREFIX = "aff"

# 上游健康/冷却（PROP-030）
UP_HEALTH_ENABLED = True
UP_HEALTH_CACHE_PREFIX = "up"
UP_HEALTH_TTL = 3600             # 健康状态 key TTL（秒）
UP_INITIAL_WINDOW = 30           # 首轮冷却窗口（秒）
UP_MAX_WINDOW = 900              # 冷却窗口上限（15min）


def _pricing_flash(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.5e-6 * i + 3e-6 * out_toks + 0.05e-6 * cr,
            "input_usd": 0.5e-6 * i, "completion_usd": 3e-6 * out_toks, "cache_read_usd": 0.05e-6 * cr}


def _pricing_lite(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.1e-6 * i + 0.4e-6 * out_toks + 0.01e-6 * cr,
            "input_usd": 0.1e-6 * i, "completion_usd": 0.4e-6 * out_toks, "cache_read_usd": 0.01e-6 * cr}


def _pricing_lite_preview(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.3e-6 * i + 2.5e-6 * out_toks + 0.03e-6 * cr,
            "input_usd": 0.3e-6 * i, "completion_usd": 2.5e-6 * out_toks, "cache_read_usd": 0.03e-6 * cr}


def _pricing_dsv4f(in_toks, out_toks, cr=0):
    """DeepSeek V4 Flash 峰谷定价（2026-08-17 生效，官方人民币价 ÷ 汇率转美元）：
    高峰（每日北京时间 9:00-12:00、14:00-18:00）：缓存命中 ¥0.10/M、未命中输入 ¥3/M、输出 ¥9/M；
    闲时：缓存命中 ¥0.05/M、未命中输入 ¥1.5/M、输出 ¥4.5/M。"""
    i = in_toks - cr
    cny = USD_TO_CNY_EXCHANGE_RATE
    hour = time.localtime().tm_hour
    if 9 <= hour < 12 or 14 <= hour < 18:
        miss_p, out_p, cache_p = 3.0, 9.0, 0.10
    else:
        miss_p, out_p, cache_p = 1.5, 4.5, 0.05
    return {"total_usd": (miss_p / cny) * 1e-6 * i + (out_p / cny) * 1e-6 * out_toks + (cache_p / cny) * 1e-6 * cr,
            "input_usd": (miss_p / cny) * 1e-6 * i, "completion_usd": (out_p / cny) * 1e-6 * out_toks,
            "cache_read_usd": (cache_p / cny) * 1e-6 * cr}


def _pricing_luna(in_toks, out_toks, cr=0):
    """GPT-5.6 Luna 官方价（2026-07-30 降价后）：$0.20 输入 / $1.20 输出 / $0.02 缓存读。"""
    i = in_toks - cr
    return {"total_usd": 0.2e-6 * i + 1.2e-6 * out_toks + 0.02e-6 * cr,
            "input_usd": 0.2e-6 * i, "completion_usd": 1.2e-6 * out_toks, "cache_read_usd": 0.02e-6 * cr}


def _pricing_glm53f(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.075e-6 * i + 0.25e-6 * out_toks + 0.015e-6 * cr,
            "input_usd": 0.075e-6 * i, "completion_usd": 0.25e-6 * out_toks, "cache_read_usd": 0.015e-6 * cr}


def _pricing_qwen38f(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.15e-6 * i + 0.47e-6 * out_toks + 0.016e-6 * cr,
            "input_usd": 0.15e-6 * i, "completion_usd": 0.47e-6 * out_toks, "cache_read_usd": 0.016e-6 * cr}


def _pricing_terra(in_toks, out_toks, cr=0):
    """GPT-5.6 Terra 官方价：$2.00 输入 / $12.00 输出 / $0.20 缓存读。"""
    i = in_toks - cr
    return {"total_usd": 2.0e-6 * i + 12.0e-6 * out_toks + 0.2e-6 * cr,
            "input_usd": 2.0e-6 * i, "completion_usd": 12.0e-6 * out_toks, "cache_read_usd": 0.2e-6 * cr}


def _pricing_sol(in_toks, out_toks, cr=0):
    """GPT-5.6 Sol 官方促销价（2026-09 官方 API 文档）：$4.00 输入 / $20.00 输出 / $0.40 缓存读
    （原 $5/$30，2026 秋季促销输入降 20%、输出降 33%，至少至 2026-11-21）。"""
    i = in_toks - cr
    return {"total_usd": 4.0e-6 * i + 20.0e-6 * out_toks + 0.4e-6 * cr,
            "input_usd": 4.0e-6 * i, "completion_usd": 20.0e-6 * out_toks, "cache_read_usd": 0.4e-6 * cr}


def _pricing_spark(in_toks, out_toks, cr=0):
    """Meta Muse Spark 1.2 Contributor（OpenRouter）：$0.10 输入 / $0.20 输出（每 M）。"""
    i = in_toks - cr
    return {"total_usd": 0.1e-6 * i + 0.2e-6 * out_toks + 0.01e-6 * cr,
            "input_usd": 0.1e-6 * i, "completion_usd": 0.2e-6 * out_toks, "cache_read_usd": 0.01e-6 * cr}


LUNA_EFFORTS = ("none", "minimal", "low", "medium", "high")


def _luna_config(channel, effort, protocol):
    config = {
        "model_name": "openai/gpt-5.6-luna" if channel == "openrouter" else "gpt-5.6-luna",
        "protocol": protocol,
        "channel": channel,
        "reasoning": {"effort": effort},
        "pricing": _pricing_luna,
    }
    if channel == "openrouter":
        config["max_tokens"] = 128000
    return config


MODEL_ALIASES = {
    "kilo": "dsv4f", "dsv4p": "dsv4-pro",
    "nano-banano": "gemini-flash-image", "nano-banano-2": "gemini-flash-image-2",
    "oc/flash": "oc/dsv4f",  # 旧名指向正式名 oc/dsv4f（oc 通道 + dsv4f 模型）
    "ark/jiangyj": "ark-jiangyj/dsv4f",
    "ark/feishu": "ark-feishu/dsv4f",
    "ark/doubao": "ark-doubao/dsv4f",
    "ark/zdht": "ark-zdht/dsv4f",
    "glmf": "glm53f",
    "qwenf": "qwen38f",
}
for _effort in LUNA_EFFORTS:
    MODEL_ALIASES[f"luna:{_effort}"] = f"or/luna:{_effort}"
MODEL_ALIASES["luna"] = "or/luna"


def resolve_alias(key: str, depth: int = 0, max_depth: int = 10) -> str:
    while key in MODEL_ALIASES and depth < max_depth:
        key = MODEL_ALIASES[key]
        depth += 1
    return key


def resolve_leaf_model(initial_model: str, upstream_id: str = "") -> str:
    """把「初始模型名 + 实际路由通道 id」解析成叶子模型名（一切皆模型日志字段）。

    优先级：
    1. 初始名经别名解析后在 MODEL_CONFIGS 且为内联（无 upstreams）→ 它本身就是叶子，返回它。
    2. 否则若给了通道 id（upstream_id），用 UPSTREAM_TO_LEAF 映射到叶子模型名。
    3. 兜底返回解析后的初始名（尽力而为）。
    路由模型（如 dsv4f）走 2：初始名不是叶子，靠 upstream_id 映射到真实叶子。
    """
    resolved = resolve_alias(initial_model or "")
    cfg = MODEL_CONFIGS.get(resolved)
    if cfg and "upstreams" not in cfg:
        return resolved
    if upstream_id:
        leaf = UPSTREAM_TO_LEAF.get(upstream_id)
        if leaf:
            return leaf
    return resolved or initial_model


MODEL_CONFIGS = {
    "flash": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": False}, "protocol": "gemini", "pricing": _pricing_flash, "channel": "gemini"},
    "think": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": True}, "protocol": "gemini", "pricing": _pricing_flash, "channel": "gemini"},
    "lite": {"model_name": "gemini-flash-lite-latest", "protocol": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite, "channel": "gemini"},
    "dsv4f": {"model_name": "deepseek-v4-flash",
              "upstreams": ["ark-zdht", "ark-jiangyj", "ark-feishu", "ark-doubao", "opencode", "openrouter", "deepseek"],
              "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ark/dsv4f": {"model_name": "deepseek-v4-flash",
                  "upstreams": ["ark-zdht", "ark-jiangyj", "ark-feishu", "ark-doubao"],
                  "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ark-jiangyj/dsv4f": {"model_name": "deepseek-v4-flash-ga-260731", "protocol": "openai-chat-completions",
                           "channel": "ark-jiangyj",
                           "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ark-feishu/dsv4f": {"model_name": "deepseek-v4-flash-ga-260731", "protocol": "openai-chat-completions",
                          "channel": "ark-feishu",
                          "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ark-doubao/dsv4f": {"model_name": "deepseek-v4-flash-ga-260731", "protocol": "openai-responses",
                          "channel": "ark-doubao",
                          "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ark-zdht/dsv4f": {"model_name": "deepseek-v4-flash-ga-260731", "protocol": "openai-chat-completions",
                        "channel": "ark-zdht",
                        "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "oc/dsv4f": {"model_name": "deepseek-v4-flash", "protocol": "openai-chat-completions", "channel": "opencode",
                   "reasoning": {"enabled": True},
                   "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "or/dsv4f": {"model_name": "deepseek/deepseek-v4-flash-0731", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 384000, "pricing": _pricing_dsv4f, "extra_body": {"provider": {"only": ["deepseek"]}}},
    "flash:or": {"model_name": "google/gemini-3-flash-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "tools_mode": "gemini", "channel": "openrouter"},
    "think:or": {"model_name": "google/gemini-3-flash-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "tools_mode": "gemini", "channel": "openrouter"},
    "lite:or": {"model_name": "google/gemini-2.5-flash-lite", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "tools_mode": "gemini", "channel": "openrouter"},
    "lite-preview": {"model_name": "gemini-3.5-flash-lite", "protocol": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite_preview, "channel": "gemini"},
    "lite-preview:or": {"model_name": "google/gemini-3.5-flash-lite", "protocol": "openai-chat-completions", "reasoning": {"effort": "minimal"}, "tools_mode": "gemini", "channel": "openrouter"},
    "auto": {"model_name": "openrouter/auto", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "channel": "openrouter"},
    "dsv4-flash": {"model_name": "deepseek/deepseek-v4-flash-0731", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "max_tokens": 384000, "pricing": _pricing_dsv4f, "extra_body": {"provider": {"only": ["deepseek"]}}, "channel": "openrouter"},
    "dsv4f:none": {"model_name": "deepseek-v4-flash",
                   "upstreams": ["ark-zdht", "ark-jiangyj", "ark-feishu", "ark-doubao", "opencode", "openrouter", "deepseek"],
                   "reasoning": {"enabled": False, "effort": "none"},
                   "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "dsv4f:max": {"model_name": "deepseek/deepseek-v4-flash-0731", "protocol": "openai-chat-completions", "reasoning": {"effort": "max"}, "max_tokens": 384000, "pricing": _pricing_dsv4f, "extra_body": {"provider": {"only": ["deepseek"]}}, "channel": "openrouter"},
    "dsv4-pro": {"model_name": "deepseek/deepseek-v4-pro", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "max_tokens": 384000, "extra_body": {"provider": {"only": ["deepseek"]}}, "channel": "openrouter"},
    "ling": {"model_name": "inclusionai/ling-3.0-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": False}},
    "glm53f": {"model_name": "z-ai/glm-5.3-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 131072, "pricing": _pricing_glm53f},
    "qwen38f": {"model_name": "qwen/qwen3.8-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 131072, "pricing": _pricing_qwen38f},
    "spark": {"model_name": "meta/muse-spark-1.2-contributor", "protocol": "openai-chat-completions",
               "channel": "openrouter", "reasoning": {"enabled": True},
               "max_tokens": 384000, "pricing": _pricing_spark},
    "ds/flash": {"model_name": "deepseek-v4-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "high"}, "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ds/flash:none": {"model_name": "deepseek-v4-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "none"}, "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "ds/flash:max": {"model_name": "deepseek-v4-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "max"}, "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "flux-klein": {"openrouter_model_name": "black-forest-labs/flux.2-klein-4b", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter"},
    "flux-pro": {"openrouter_model_name": "black-forest-labs/flux.2-pro", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter"},
    "seedream": {"openrouter_model_name": "bytedance-seed/seedream-4.5", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter"},
    "gemini-flash-image": {"openrouter_model_name": "google/gemini-2.5-flash-image", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter"},
    "gemini-flash-image-2": {"openrouter_model_name": "google/gemini-3.1-flash-image-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter"},
}

for _effort in LUNA_EFFORTS:
    MODEL_CONFIGS[f"luna:{_effort}"] = _luna_config("rawchat", _effort, "openai-responses")
MODEL_CONFIGS["luna"] = _luna_config("rawchat", "medium", "openai-responses")

for _effort in LUNA_EFFORTS:
    MODEL_CONFIGS[f"or/luna:{_effort}"] = _luna_config("openrouter", _effort, "openai-chat-completions")
MODEL_CONFIGS["or/luna"] = _luna_config("openrouter", "medium", "openai-chat-completions")
for _effort in ("none", "minimal", "low", "medium", "high"):
    MODEL_CONFIGS[f"terra:{_effort}"] = {
        "model_name": "gpt-5.6-terra",
        "protocol": "openai-responses",
        "channel": "rawchat",
        "reasoning": {"effort": _effort},
        "pricing": _pricing_terra,
    }
MODEL_CONFIGS["terra"] = {
    "model_name": "gpt-5.6-terra",
    "protocol": "openai-responses",
    "channel": "aicodemirror",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_terra,
}
# aicodemirror 上游（OpenAI Responses 协议），与 rawchat 同族，按 effort 分档。
# 通过 jyj.cx/aicm/terra 或 aicm/terra 使用（见 chat.py _route_request）。
for _effort in ("none", "minimal", "low", "medium", "high"):
    MODEL_CONFIGS[f"aicm/terra:{_effort}"] = {
        "model_name": "gpt-5.6-terra",
        "protocol": "openai-responses",
        "channel": "aicodemirror",
        "reasoning": {"effort": _effort},
        "pricing": _pricing_terra,
    }
MODEL_CONFIGS["aicm/terra"] = {
    "model_name": "gpt-5.6-terra",
    "protocol": "openai-responses",
    "channel": "aicodemirror",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_terra,
}
for _effort in ("none", "minimal", "low", "medium", "high"):
    MODEL_CONFIGS[f"sol:{_effort}"] = {
        "model_name": "gpt-5.6-sol",
        "protocol": "openai-responses",
        "channel": "rawchat",
        "reasoning": {"effort": _effort},
        "pricing": _pricing_sol,
    }
MODEL_CONFIGS["sol"] = {
    "model_name": "gpt-5.6-sol",
    "protocol": "openai-responses",
    "channel": "aicodemirror",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_sol,
}
# aicodemirror 上游的 Sol（默认档），与 aicm/terra 同族。
for _effort in ("none", "minimal", "low", "medium", "high"):
    MODEL_CONFIGS[f"aicm/sol:{_effort}"] = {
        "model_name": "gpt-5.6-sol",
    "protocol": "openai-responses",
    "channel": "aicodemirror",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_sol,
}

# ChatGPT Codex 订阅上游（PROP-081/084）：OpenAI OAuth 凭证（~/.pi/agent/auth.json），
# 经 codex 通道（chatgpt.com/backend-api + /codex/responses + OAuth 自动刷新）。
# 通过 codex/luna 等使用（ModelRouter codex 前缀 join_key=True）。
for _effort in ("none", "minimal", "low", "medium", "high"):
    MODEL_CONFIGS[f"codex/luna:{_effort}"] = {
        "model_name": "gpt-5.6-luna",
        "protocol": "openai-responses",
        "channel": "codex",
        "reasoning": {"effort": _effort},
        "pricing": _pricing_luna,
    }
MODEL_CONFIGS["codex/luna"] = {
    "model_name": "gpt-5.6-luna",
    "protocol": "openai-responses",
    "channel": "codex",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_luna,
}
MODEL_CONFIGS["aicm/sol"] = {
    "model_name": "gpt-5.6-sol",
    "protocol": "openai-responses",
    "channel": "aicodemirror",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_sol,
}

_DEFAULT_MEM0_BASE = os.path.expanduser("~/.local/share/mem0")
MEM0_BASE = os.environ.get("MEM0_DIR", _DEFAULT_MEM0_BASE)
MEM0_VECTOR_PATH = os.path.join(MEM0_BASE, "qdrant")
MEM0_LLM_MODEL = "google/gemini-2.5-flash-lite"
MEM0_EMBEDDER_MODEL = "openai/text-embedding-3-small"

# 向量服务默认模型（/v1/embeddings 与 /v1/rerank，OpenRouter 侧模型 id）
VECTOR_EMBEDDING_MODEL = "openai/text-embedding-3-small"
VECTOR_RERANK_MODEL = "qwen/qwen3-reranker-8b"
MEM0_SEARCH_LIMIT = 5
MEM0_CONTEXT_TEMPLATE = """# 用户画像（仅作背景，勿让回答围绕用户展开）
以下信息仅供在必要时理解用户语境。回答时必须以「对当前问题的专业、详细论述」为主干，不要贴满个人标签，不要令回答变成对用户的介绍；若与当前对话冲突则以当前对话为准。

<user_memory>
{memories}
</user_memory>
"""
MEM0_MAX_RETRIES = 3
MEM0_RETRY_BACKOFF_BASE = 1.0

# 启动校验（PROP-010/070）：MODEL_CONFIGS 引用的路由候选（upstreams）必须是已注册的 CHANNELS 通道。
# 该校验需访问 CHANNELS（providers.channel），settings 反向 import 会循环，故放在 routing.py 模块级。
# （叶子显式通道校验见下方，settings 自身可做。）

# 启动校验（PROP-070）：叶子（无 upstreams）必须显式通道——channel 引用、内联 base_url/api_key，二选一，
# 否则靠协议默认兜底。显式化原则：不依赖兜底（新增模型若漏写会在此启动即报错，而非默默打错目标）。
for _mk, _cfg in MODEL_CONFIGS.items():
    if "upstreams" in _cfg:
        continue  # 路由模型走候选列表，不需要通道
    _has_channel = "channel" in _cfg
    _has_inline = "base_url" in _cfg and "api_key" in _cfg
    if not (_has_channel or _has_inline):
        raise ValueError(
            f"MODEL_CONFIGS[{_mk}] 叶子模型未显式通道（缺 channel 或 base_url/api_key），"
            f"请补 channel 引用或内联通道，勿依赖协议默认：{_cfg}"
        )
