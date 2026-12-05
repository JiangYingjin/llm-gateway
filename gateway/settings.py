import os
import time
import urllib3
from .secrets import (  # noqa: E501
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL, CLASH_PROXY_URL, GEMINI_API_KEY,
    DEEPSEEK_API_KEY, _secret,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
if CLASH_PROXY_URL and CLASH_PROXY_URL not in ("direct", "none"):
    os.environ["HTTP_PROXY"] = CLASH_PROXY_URL
    os.environ["HTTPS_PROXY"] = CLASH_PROXY_URL
os.environ["PYTHONHTTPSVERIFY"] = "0"

DEBUG = False
CHAT_COMPLETIONS_DEBUG = False
CHAT_COMPLETIONS_LOG_MONGO = True
CHAT_RAW_STREAM_LOG_MONGO = True
USD_TO_CNY_EXCHANGE_RATE = 6.7363

# ── 出口策略：OpenRouter 一律走 mihomo 代理（2026-11-16 调整）──────────────
# 早前按「厂商」分流（国产直连）来自 5k prompt 的结论；200k 真实负载下直连反而更慢：
# 请求体 0.8–1.3MB，国内直连 Cloudflare 上行仅 0.7MB/s，跨境 RTT 也更高——
# 实测 200k prompt TTFT：直连 1.65s vs 代理 0.79s，且代理轮次间更稳（极差 1.15x）。
# 见 ~/.agents/docs/mihomo/openrouter-link-stability-and-conditional-reload-20261116.md
# 默认全部走代理；LLM_DIRECT_CN_MODELS=1 可恢复「国产模型直连」做对照实验。
#   ""              → 直连（proxy=None，绕开机场隧道）
#   CLASH_PROXY_URL → 走 mihomo（按规则/策略组选节点）
DIRECT_MODEL_ORGS = frozenset({
    "deepseek", "qwen", "z-ai", "moonshotai", "minimax",
    "inclusionai", "stepfun", "xiaomi", "baidu", "tencent", "bytedance",
})
LLM_DIRECT_CN_MODELS = os.environ.get("LLM_DIRECT_CN_MODELS", "0") not in (
    "0", "false", "False", "no",
)


def model_proxy(model_name: str, default=CLASH_PROXY_URL):
    """出口地址：默认走 mihomo；开启直连实验时，国产厂商返回 ""（直连）。"""
    if not LLM_DIRECT_CN_MODELS:
        return default
    name = model_name or ""
    org = name.split("/", 1)[0].lower() if "/" in name else ""
    return "" if org in DIRECT_MODEL_ORGS else default

# 2026-11-19：ark / oc 通道全量停用，URL 常量一并注释；恢复时同步恢复 channel/路由/别名。
# ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
# ARK_CODING_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
# ARK_AGENT_BASE_URL = "https://ark.cn-beijing.volces.com/api/plan/v3"
# OPENCODE_BASE_URL = "https://opencode.ai/zen/go/v1"
# 2026-11-19：kimi 通道全量停用，URL 常量一并注释；恢复时同步恢复 channel/路由/别名/叶子。
# KIMI_CODING_BASE_URL = "https://api.kimi.com/coding/v1"
OPENROUTER_REFERER = _secret("OPENROUTER_REFERER", "", "https://example.com")
OPENROUTER_TITLE = _secret("OPENROUTER_TITLE", "", "LLM Gateway")
VERTEXAI_CONFIG = {
    "vertexai": True,
    "project": os.environ.get("VERTEX_PROJECT", ""),
    "location": os.environ.get("VERTEX_LOCATION", "global"),
}

# 模型图的事实源在 modelcfg.py（ENDPOINTS / ROUTES / VARIANTS / ALIASES）；
# 本文件只保留定价、通道/URL 常量，以及供元信息/测试使用的 MODEL_CONFIGS 兼容视图。

# 「一切皆模型」：日志直接记录请求入口或最终叶子模型名，不再通过通道反推叶子。

# 上游健康/冷却（PROP-030 / PROP-090：状态挂在端点）
UP_HEALTH_ENABLED = True
UP_HEALTH_CACHE_PREFIX = "up"
UP_HEALTH_TTL = 3600             # 健康状态 key TTL（秒）
UP_INITIAL_WINDOW = 30           # 首轮冷却窗口（秒）
UP_QUOTA_INITIAL_WINDOW = 10     # 429/限流类首轮窗口（秒）：软冷却，窗口同时是探测间隔
UP_MAX_WINDOW = 900              # 冷却窗口上限（15min）


def _pricing_flash(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.5e-6 * i + 3e-6 * out_toks + 0.05e-6 * cr,
            "input_usd": 0.5e-6 * i, "completion_usd": 3e-6 * out_toks, "cache_read_usd": 0.05e-6 * cr}


def _pricing_gemini_flash(in_toks, out_toks, cr=0):
    """Gemini 3.8 Flash 官方价（$/1M token，含 thinking 输出）。

    Google 当前给出的初始价持续到 2026-12-31；2027-01-01 起切换到标准价。
    网关按请求发生时的日期计算，避免跨年度后继续使用旧价格。
    """
    i = in_toks - cr
    introductory = (time.localtime().tm_year, time.localtime().tm_mon, time.localtime().tm_mday) <= (2026, 12, 31)
    input_price, output_price, cache_price = (
        (0.75, 3.75, 0.075) if introductory else (1.50, 7.50, 0.15)
    )
    return {
        "total_usd": input_price * 1e-6 * i + output_price * 1e-6 * out_toks + cache_price * 1e-6 * cr,
        "input_usd": input_price * 1e-6 * i,
        "completion_usd": output_price * 1e-6 * out_toks,
        "cache_read_usd": cache_price * 1e-6 * cr,
    }


def _pricing_gemini_neon(in_toks, out_toks, cr=0):
    """Gemini 4 Neon 官方标价（$/1M token，含 thinking 输出）。

    2026-11 社区实测：输入 $3、缓存读 $0.15（95% 折扣）、输出 $15，按 API 标价
    1 倍扣费（见 ~/.agents/docs/llm-gateway/antigravity-cliproxyapi-mihomo.md）。
    """
    i = in_toks - cr
    return {
        "total_usd": 3e-6 * i + 15e-6 * out_toks + 0.15e-6 * cr,
        "input_usd": 3e-6 * i,
        "completion_usd": 15e-6 * out_toks,
        "cache_read_usd": 0.15e-6 * cr,
    }


def _pricing_lite(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.1e-6 * i + 0.4e-6 * out_toks + 0.01e-6 * cr,
            "input_usd": 0.1e-6 * i, "completion_usd": 0.4e-6 * out_toks, "cache_read_usd": 0.01e-6 * cr}


def _pricing_haiku(in_toks, out_toks, cr=0, cache_write_tokens=0):
    """Claude Haiku 5.5 OpenRouter 参考价；>100K 上下文时 cache write 为 $0.625/M。"""
    cr = min(max(int(cr or 0), 0), max(int(in_toks or 0), 0))
    cw = min(max(int(cache_write_tokens or 0), 0), max(int(in_toks or 0) - cr, 0))
    uncached = max(int(in_toks or 0) - cr - cw, 0)
    write_rate = 0.625 if int(in_toks or 0) > 100_000 else 0.125
    input_usd = 0.10e-6 * uncached + write_rate * 1e-6 * cw
    cache_read_usd = 0.01e-6 * cr
    completion_usd = 0.50e-6 * max(int(out_toks or 0), 0)
    return {"total_usd": input_usd + cache_read_usd + completion_usd,
            "input_usd": input_usd, "completion_usd": completion_usd,
            "cache_read_usd": cache_read_usd, "cache_write_usd": write_rate * 1e-6 * cw}


def _pricing_claude_sonnet(in_toks, out_toks, cr=0):
    """Claude Sonnet 5.5 官方价：$2/M 输入、$10/M 输出、$0.10/M 缓存读。"""
    cr = min(max(int(cr or 0), 0), max(int(in_toks or 0), 0))
    uncached = max(int(in_toks or 0) - cr, 0)
    input_usd = 2e-6 * uncached
    cache_read_usd = 0.10e-6 * cr
    completion_usd = 10e-6 * max(int(out_toks or 0), 0)
    return {"total_usd": input_usd + cache_read_usd + completion_usd,
            "input_usd": input_usd, "completion_usd": completion_usd,
            "cache_read_usd": cache_read_usd}


def _pricing_lite_preview(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.3e-6 * i + 2.5e-6 * out_toks + 0.03e-6 * cr,
            "input_usd": 0.3e-6 * i, "completion_usd": 2.5e-6 * out_toks, "cache_read_usd": 0.03e-6 * cr}


def _pricing_dsv4f(in_toks, out_toks, cr=0):
    """DeepSeek V4.1 Flash 官方美元峰谷价（2026-09-10 生效）。"""
    i = in_toks - cr
    t = time.localtime()
    is_peak = t.tm_wday < 5 and (9 <= t.tm_hour < 12 or 14 <= t.tm_hour < 18)
    if is_peak:
        miss_p, out_p, cache_p = 0.30, 1.20, 0.006
    else:
        miss_p, out_p, cache_p = 0.15, 0.60, 0.003
    return {"total_usd": miss_p * 1e-6 * i + out_p * 1e-6 * out_toks + cache_p * 1e-6 * cr,
            "input_usd": miss_p * 1e-6 * i, "completion_usd": out_p * 1e-6 * out_toks,
            "cache_read_usd": cache_p * 1e-6 * cr}


def _pricing_luna(in_toks, out_toks, cr=0):
    """GPT-6 Luna 标准模式：$0.10 输入 / $0.50 输出 / $0.01 缓存读。"""
    i = in_toks - cr
    return {"total_usd": 0.1e-6 * i + 0.5e-6 * out_toks + 0.01e-6 * cr,
            "input_usd": 0.1e-6 * i, "completion_usd": 0.5e-6 * out_toks, "cache_read_usd": 0.01e-6 * cr}


def _pricing_luna_fast(in_toks, out_toks, cr=0):
    """GPT-6 Luna Fast mode：标准模式 2 倍。"""
    i = in_toks - cr
    return {"total_usd": 0.2e-6 * i + 1.0e-6 * out_toks + 0.02e-6 * cr,
            "input_usd": 0.2e-6 * i, "completion_usd": 1.0e-6 * out_toks, "cache_read_usd": 0.02e-6 * cr}


def _pricing_terra(in_toks, out_toks, cr=0):
    """GPT-6.1 Terra 标准模式：$1.00 输入 / $5.00 输出 / $0.05 缓存读。"""
    i = in_toks - cr
    return {"total_usd": 1.0e-6 * i + 5.0e-6 * out_toks + 0.05e-6 * cr,
            "input_usd": 1.0e-6 * i, "completion_usd": 5.0e-6 * out_toks, "cache_read_usd": 0.05e-6 * cr}


def _pricing_terra_fast(in_toks, out_toks, cr=0):
    """GPT-6.1 Terra Fast mode：标准模式 2 倍。"""
    i = in_toks - cr
    return {"total_usd": 2.0e-6 * i + 10.0e-6 * out_toks + 0.10e-6 * cr,
            "input_usd": 2.0e-6 * i, "completion_usd": 10.0e-6 * out_toks, "cache_read_usd": 0.10e-6 * cr}


def _pricing_glm53f(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.075e-6 * i + 0.25e-6 * out_toks + 0.015e-6 * cr,
            "input_usd": 0.075e-6 * i, "completion_usd": 0.25e-6 * out_toks, "cache_read_usd": 0.015e-6 * cr}


def _pricing_qwen38f(in_toks, out_toks, cr=0):
    i = in_toks - cr
    return {"total_usd": 0.15e-6 * i + 0.47e-6 * out_toks + 0.016e-6 * cr,
            "input_usd": 0.15e-6 * i, "completion_usd": 0.47e-6 * out_toks, "cache_read_usd": 0.016e-6 * cr}


# GPT Image 2 / Images API 计价（USD / token）。
# 官方按 token 计费，OpenRouter `openai/gpt-image-2` 公布的等价单价（2026-11-18 核实）：
#   文本输入 $5/M、图片输入 $8/M、图片输出 $30/M、文本输出 $8/M、缓存读 $1.25（文本）/$2（图片）/M。
# 与 chat 的 pricing(in,out,cr) 不同：Images 必须按 input/output details 里的 text/image 分量分开算，
# 因此使用独立函数 price_image_usage()。
IMAGE_PRICING_USD_PER_TOKEN = {
    "text_input": 5.0e-6,
    "image_input": 8.0e-6,
    "text_output": 8.0e-6,
    "image_output": 30.0e-6,
    "text_cache_read": 1.25e-6,
    "image_cache_read": 2.0e-6,
}
# 1-mini（text in $2/M、image in $2.5/M、image out $8/M）曾评估为低价档，
# 因官方已标 Deprecated（OpenRouter 记录 2026-12-01 下线）已从模型线移除，不再注册。
# 按上游 model_name 覆盖（新图片模型若价格不同，在此登记，勿改默认表）。
# 2.6 Sunburst / Flare 官方单价与 2 相同（2026-11-18 核实），显式登记便于后续分叉。
IMAGE_PRICING_BY_MODEL = {
    "gpt-image-2": IMAGE_PRICING_USD_PER_TOKEN,  # 历史模型，仅保留回放计价
    "gpt-image-2.6-sunburst": IMAGE_PRICING_USD_PER_TOKEN,
    "gpt-image-2.6-flare": IMAGE_PRICING_USD_PER_TOKEN,
}


def price_image_usage(usage: dict, model_name: str = "") -> dict:
    """Images usage → USD 成本明细（input/completion/cache 三段）。

    上游 usage 形如：
        {"input_tokens": 13, "input_tokens_details": {"text_tokens": 13, "image_tokens": 0},
         "output_tokens": 343, "output_tokens_details": {"text_tokens": 0, "image_tokens": 343}}
    缺明细时退化：输入按文本、输出按图片计价（避免漏记最贵的图片输出）。
    """
    rates = IMAGE_PRICING_BY_MODEL.get(model_name or "") or IMAGE_PRICING_USD_PER_TOKEN
    u = usage or {}
    in_det = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    out_det = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
    text_in = int(in_det.get("text_tokens") or 0)
    image_in = int(in_det.get("image_tokens") or 0)
    cached = int(in_det.get("cached_tokens") or 0)
    if not (text_in or image_in):
        text_in = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
    text_out = int(out_det.get("text_tokens") or 0)
    image_out = int(out_det.get("image_tokens") or 0)
    if not (text_out or image_out):
        image_out = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
    # cached_tokens 是输入的子集：先从文本输入里扣掉，再按缓存单价单列，避免重复计价
    text_in = max(0, text_in - cached)
    input_usd = (
        text_in * rates["text_input"]
        + image_in * rates["image_input"]
        + cached * rates["text_cache_read"]
    )
    completion_usd = text_out * rates["text_output"] + image_out * rates["image_output"]
    return {
        "total_usd": input_usd + completion_usd,
        "input_usd": input_usd,
        "completion_usd": completion_usd,
        "cache_read_usd": cached * rates["text_cache_read"],
    }


def _pricing_spark(in_toks, out_toks, cr=0):
    """Meta Muse Spark 1.2 Contributor（OpenRouter）：$0.10 输入 / $0.20 输出（每 M）。"""
    i = in_toks - cr
    return {"total_usd": 0.1e-6 * i + 0.2e-6 * out_toks + 0.01e-6 * cr,
            "input_usd": 0.1e-6 * i, "completion_usd": 0.2e-6 * out_toks, "cache_read_usd": 0.01e-6 * cr}


# 2026-11-19：kimi 通道全量停用，定价函数一并注释；恢复时取消注释并加回叶子。
# def _pricing_kimi_k3_api(in_toks, out_toks, cr=0):
#     """Kimi K3 API 参考价（USD/M tokens，官方当前价）。"""
#     i = in_toks - cr
#     return {"total_usd": 3.0e-6 * i + 15.0e-6 * out_toks + 0.30e-6 * cr,
#             "input_usd": 3.0e-6 * i, "completion_usd": 15.0e-6 * out_toks,
#             "cache_read_usd": 0.30e-6 * cr}
#
#
# def _pricing_kimi_k28_api(in_toks, out_toks, cr=0):
#     """Kimi K2.8 API 参考价（USD/M tokens）。
#
#     Moonshot 未公布 K2.8 单独 API 价，按 K2.7 Code 原档沿用；
#     官方确认 K2.8 继续复用上游模型 ID kimi-for-coding，订阅额度扣减口径不变。
#     """
#     i = in_toks - cr
#     return {"total_usd": 0.95e-6 * i + 4.0e-6 * out_toks + 0.19e-6 * cr,
#             "input_usd": 0.95e-6 * i, "completion_usd": 4.0e-6 * out_toks,
#             "cache_read_usd": 0.19e-6 * cr}
#
#
# def _pricing_kimi_k28_highspeed(in_toks, out_toks, cr=0):
#     """Kimi K2.8 HighSpeed：按 Coding Plan 3 倍额度折算 API 参考价。"""
#     cost = _pricing_kimi_k28_api(in_toks, out_toks, cr)
#     return {key: value * 3 for key, value in cost.items()}


LUNA_MODEL_NAME = "gpt-6-luna"
LUNA_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _luna_effort(effort):
    """旧 `minimal` 名称保留兼容，但 GPT-6 Luna 上游请求改用官方 `low`。"""
    return "low" if effort == "minimal" else effort


def _luna_config(channel, effort, protocol):
    config = {
        "model_name": f"openai/{LUNA_MODEL_NAME}" if channel == "openrouter" else LUNA_MODEL_NAME,
        "protocol": protocol,
        "channel": channel,
        "reasoning": {"effort": _luna_effort(effort)},
        "pricing": _pricing_luna,
    }
    if channel == "openrouter":
        config["max_tokens"] = 128000
    return config


def resolve_alias(key: str, depth: int = 0, max_depth: int = 10) -> str:
    while key in MODEL_ALIASES and depth < max_depth:
        key = MODEL_ALIASES[key]
        depth += 1
    return key


def resolve_leaf_model(initial_model: str, leaf_model: str = "") -> str:
    """返回请求实际使用的叶子模型名。"""
    return leaf_model or resolve_alias(initial_model or "") or initial_model


# ---- 模型模态能力（input/output modalities）----
# 命名对齐 OpenAI 模型 catalog / OpenRouter 的 architecture 字段。
# 与请求侧 params["modalities"] 严格区分：后者是客户端要求「输出」什么模态，本处是模型「能力」声明。
# 判定依据（实测 + 权威文档）见 docs/image-input-capabilities.md。
# 保守默认：未显式声明 input_modalities 的叶子按纯文本处理——新增模型若支持图像必须显式声明，
# 避免「新模型被静默当成支持图像」而导致运行期静默降级。
TEXT_ONLY = ("text",)
TEXT_IMAGE = ("text", "image")
IMAGE_OUTPUT = ("text", "image")
# Images API 原生图片模型：只产出图片（与 chat 侧 flux/seedream 等 text+image 不同）。
IMAGE_ONLY = ("image",)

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

def input_modalities_of(model_key: str) -> list:
    """模型可接受的输入模态。

    - 叶子：读自身 input_modalities（未声明 = 纯文本，保守默认）
    - 路由：取候选并集——表示「该模型可接受这些模态」；实际是否落到某个叶子，
      由 resolve_and_merge / next_failover 的 require_input 过滤保证只选支持的叶子。
    """
    key = resolve_alias(model_key or "") or model_key
    cfg = MODEL_CONFIGS.get(key) or MODEL_CONFIGS.get(model_key) or {}
    cands = cfg.get("candidates")
    if cands:
        out: list = []
        for c in cands:
            for m in input_modalities_of(c):
                if m not in out:
                    out.append(m)
        return out
    return list(cfg.get("input_modalities") or TEXT_ONLY)


def output_modalities_of(model_key: str) -> list:
    """模型可产生的输出模态（未声明 = 纯文本）。"""
    key = resolve_alias(model_key or "") or model_key
    cfg = MODEL_CONFIGS.get(key) or MODEL_CONFIGS.get(model_key) or {}
    return list(cfg.get("output_modalities") or ("text",))


def supports_image_input(model_key: str) -> bool:
    """该模型能否处理图像输入（路由按候选并集判定）。"""
    return "image" in input_modalities_of(model_key)


def reasoning_of(model_key: str) -> dict:
    """模型的推理/思考能力声明，供 /v1/models 对外暴露（ZCode 等客户端据此展示思考过程）。

    - 叶子：读自身 reasoning（形态如 {"enabled": True} 或 {"effort": "high"}）
    - 路由：取候选并集——任一候选支持推理即视为该模型支持；汇总候选出现的 effort 作为档位。
      全部候选都显式关闭时才判定不支持。

    对外结构对齐 OpenRouter 的 reasoning 元信息习惯：
        {"enabled": bool, "variants": [...], "defaultVariant": "..."}
    不支持时只返回 {"enabled": False}，避免客户端渲染空的档位选择器。
    """
    key = resolve_alias(model_key or "") or model_key
    cfg = MODEL_CONFIGS.get(key) or MODEL_CONFIGS.get(model_key) or {}

    declared: list = []
    cands = cfg.get("candidates")
    if cands:
        for c in cands:
            leaf = MODEL_CONFIGS.get(c)
            if leaf and "candidates" not in leaf:
                declared.append(leaf.get("reasoning") or {})
            elif leaf:
                declared.append(reasoning_of(c))
    elif isinstance(cfg.get("reasoning"), dict):
        declared.append(cfg["reasoning"])

    variants: list = []
    any_enabled = False
    default = None
    for r in declared:
        if not r or r.get("enabled") is False:
            continue
        any_enabled = True
        eff = r.get("effort")
        if eff and eff not in variants:
            variants.append(eff)
        if default is None:
            default = eff

    if not any_enabled:
        return {"enabled": False}
    out = {"enabled": True}
    if variants:
        out["variants"] = variants
        out["defaultVariant"] = default or variants[0]
    return out


# ── PROP-090：modelcfg 成为唯一真值 ─────────────────────────────────
# 旧 MODEL_CONFIGS/MODEL_ALIASES 仅作为物化兼容视图（元信息/测试/过渡期代码）；
# 新解析路径（resolver.py）只读 modelcfg.ENDPOINTS / ROUTES / VARIANTS / ALIASES。
from . import modelcfg as _modelcfg  # noqa: E402

MODEL_CONFIGS = _modelcfg.legacy_model_configs()
MODEL_ALIASES = _modelcfg.ALIASES
CODEX_MODEL_SLUGS = _modelcfg.CODEX_MODEL_SLUGS
