import os
import time
import urllib3
from .secrets import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, CLASH_PROXY_URL, GEMINI_API_KEY, DEEPSEEK_API_KEY  # noqa: E501

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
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
# 见 ~/.cursor/docs/mihomo/openrouter-link-stability-and-conditional-reload-20261116.md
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
OPENROUTER_REFERER = "https://jyj.cx"
OPENROUTER_TITLE = "JYJ.cx"
VERTEXAI_CONFIG = {"vertexai": True, "project": "default-6871f", "location": "global"}

# 模型图：策略模型通过 candidates 直接引用叶子模型名，由路由按优先级/健康选择。
# cost_level/time_windows 基于真实每亿成本（PROP-060，见 docs/llm/volcengine-agent-plan-afp.md、opencode-go.md）：
#   公司 ark ¥0（免费）> oc 闲时 ¥2.90 > 方舟 Medium 折扣 ¥4.60 > oc 高峰 ¥5.80 > openrouter ¥14.45（储值已付）> 官方 ¥14.45
#   原则：便宜的永远优先；openrouter 虽学校储值已付（边际低），但额度有限要省着用，只略优于同价的官方。

# 「一切皆模型」：日志直接记录请求入口或最终叶子模型名，不再通过通道反推叶子。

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


# 2026-11-19：rawchat / aicodemirror 通道全量停用，terra/sol 定价函数一并注释。
# def _pricing_terra(in_toks, out_toks, cr=0):
#     """GPT-5.6 Terra 官方价：$2.00 输入 / $12.00 输出 / $0.20 缓存读。"""
#     i = in_toks - cr
#     return {"total_usd": 2.0e-6 * i + 12.0e-6 * out_toks + 0.2e-6 * cr,
#             "input_usd": 2.0e-6 * i, "completion_usd": 12.0e-6 * out_toks, "cache_read_usd": 0.2e-6 * cr}
#
#
# def _pricing_sol(in_toks, out_toks, cr=0):
#     """GPT-5.6 Sol 官方促销价（2026-09 官方 API 文档）：$4.00 输入 / $20.00 输出 / $0.40 缓存读
#     （原 $5/$30，2026 秋季促销输入降 20%、输出降 33%，至少至 2026-11-21）。"""
#     i = in_toks - cr
#     return {"total_usd": 4.0e-6 * i + 20.0e-6 * out_toks + 0.4e-6 * cr,
#             "input_usd": 4.0e-6 * i, "completion_usd": 20.0e-6 * out_toks, "cache_read_usd": 0.4e-6 * cr}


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


MODEL_ALIASES = {
    "kilo": "dsf",
    "dsf": "dsv4f",  # dsf 短名，与 kilo 同为 dsv4f 的别名（元信息/定价/候选完全同源）
    # dsv4f 命名空间短名：显式映射到已注册目标，避免前缀路由退回全局别名。
    "or/dsf": "or/dsv4f",
    # 2026-11-19 全量停用 ark / oc：别名一并注释；恢复时同步恢复叶子、通道与路由规则。
    # "ark/dsf": "ark/dsv4f",
    # "ark-jiangyj/dsf": "ark-jiangyj/dsv4f",
    # "ark-feishu/dsf": "ark-feishu/dsv4f",
    # "ark-doubao/dsf": "ark-doubao/dsv4f",
    # "oc/dsf": "oc/dsv4f",
    # Antigravity Gemini 3.8 Flash：对外保留逐级模型名，最终落到 CPA Responses 叶子。
    "gemini-flash": "gemini-3.8-flash",
    "gemini-3.8-flash": "google/gemini-3.8-flash",
    "google/gemini-3.8-flash": "google-csjiangyj/gemini-3.8-flash",
    "google-csjiangyj/gemini-3.8-flash": "google-csjiangyj/gemini-3.8-flash:high",
    # Nano Banana 预设：规范拼写为 nano-banano*；nano-banana* 是兼容旧脚本/旧文档的别名。
    "nano-banano": "gemini-flash-image", "nano-banano-2": "gemini-flash-image-2",
    "nano-banana": "gemini-flash-image", "nano-banana-2": "gemini-flash-image-2",
    # 旧 Codex 内置 image_gen 工具/旧脚本写死 gpt-image-2；网关已升级到 2.6，
    # 保留兼容别名并在响应头 X-Image-Model-Alias 标注，避免静默升级。
    "gpt-image-2": "gpt-image-2.6-flare",
    "gpt-image-2-codex": "gpt-image-2.6-flare",
    "codex/gpt-image-2": "gpt-image-2.6-flare",
    "openai/gpt-image-2": "gpt-image-2.6-flare",
    # "oc/flash": "oc/dsv4f",  # oc 通道停用（2026-09-19，OC Go 订阅取消），恢复见候选处注释
    # 2026-11-19 全量停用 ark / oc：以下别名一并注释。
    # "ark/jiangyj": "ark-jiangyj/dsv4f",
    # "ark/feishu": "ark-feishu/dsv4f",
    # "ark/doubao": "ark-doubao/dsv4f",
    # 2026-11-19 全量停用 kimi：别名一并注释；恢复时同步恢复叶子、通道与路由规则。
    # "kimi": "kimi/k2.8",
    # "kimi/k2.8-fast": "kimi/k2.8-highspeed",
    "or/lite": "lite:or",
    "glmf": "glm53f",
    "qwenf": "qwen38f",
}
# 2026-11-19 全量停用 rawchat / aicm：rawchat/* 别名一并注释。
# for _effort in LUNA_EFFORTS:
#     MODEL_ALIASES[f"rawchat/luna:{_effort}"] = f"or/luna:{_effort}"
# MODEL_ALIASES["rawchat/luna"] = "or/luna"
MODEL_ALIASES["luna-fast"] = "codex/luna-fast"  # 普通模型名下的 Codex Fast 路由别名
for _effort in LUNA_EFFORTS:
    MODEL_ALIASES[f"luna-fast:{_effort}"] = f"codex/luna-fast:{_effort}"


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

MODEL_CONFIGS = {
    "flash": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": False}, "protocol": "gemini", "pricing": _pricing_flash, "channel": "gemini", "input_modalities": TEXT_IMAGE},
    "think": {"model_name": "gemini-3-flash-preview", "reasoning": {"enabled": True}, "protocol": "gemini", "pricing": _pricing_flash, "channel": "gemini", "input_modalities": TEXT_IMAGE},
    "lite": {"model_name": "gemini-flash-lite-latest", "protocol": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite, "channel": "gemini", "input_modalities": TEXT_IMAGE},
    # Antigravity 叶子：模型 ID 已包含 high 档位，不额外注入 reasoning.effort。
    "google-csjiangyj/gemini-3.8-flash:high": {
        "model_name": "gemini-3.8-flash-high", "protocol": "openai-responses", "channel": "cpa",
        "max_tokens": 65536, "pricing": _pricing_gemini_flash, "input_modalities": TEXT_IMAGE,
    },
    # Ark 上游已弃用：DSF 策略路由不再将 Ark 纳入候选；独立 Ark 模型入口暂保留。
    "dsv4f": {"model_name": "deepseek-v4.1-flash",
              "candidates": ["or/dsv4f", "ds/flash"],  # oc/dsv4f 已停用（2026-09-19）
              "max_tokens": 384000, "pricing": _pricing_dsv4f},
    # 2026-11-19 全量停用 ark：独立入口一并注释。
    # "ark/dsv4f": {"model_name": "deepseek-v4-flash",
    #               "candidates": ["ark-feishu/dsv4f"],
    #               "max_tokens": 384000, "pricing": _pricing_dsv4f},
    # 2026-11-16 弃用 ark-jiangyj 叶子（账号过期未续费）；恢复时取消注释并加回所需候选。
    # "ark-jiangyj/dsv4f": {"model_name": "deepseek-v4-1-flash-261017", "protocol": "openai-chat-completions",
    #                        "channel": "ark-jiangyj",
    #                        "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_ONLY},
    # 2026-11-19 全量停用 ark-feishu 叶子。
    # "ark-feishu/dsv4f": {"model_name": "deepseek-v4-1-flash-261017", "protocol": "openai-chat-completions",
    #                       "channel": "ark-feishu",
    #                       "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_ONLY},
    # 2026-11-16 弃用 ark-doubao 叶子（账号过期未续费）；恢复时取消注释并加回所需候选。
    # "ark-doubao/dsv4f": {"model_name": "deepseek-v4-1-flash-261017", "protocol": "openai-responses",
    #                       "channel": "ark-doubao",
    #                       "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_ONLY},
    # 2026-11-19 全量停用 kimi（Coding Plan 停用）：五个叶子一并注释。
    # 恢复时需：取消注释下述叶子与定价函数、MODEL_ALIASES 的 kimi 别名、
    # router.py RULES["kimi"]/_match 分支、channel.py CHANNELS["kimi"]、
    # settings.py KIMI_CODING_BASE_URL、CODEX_MODEL_SLUGS 与客户端模型列表。
    # Kimi Coding Plan：官方 OpenAI 兼容端点同时支持 Chat Completions/Responses；
    # 网关统一走 Responses，保留 reasoning 与工具调用的标准事件链路。
    # pricing 使用 Kimi Open Platform API 参考价；Coding Plan 本身按订阅额度扣减，
    # 不等同于这里记录的逐 token API 成本。HighSpeed 没有单独 API SKU，按 Coding Plan 3 倍额度折算。
    # "kimi/k3": {"model_name": "k3", "protocol": "openai-responses", "channel": "kimi",
    #             "reasoning": {"effort": "high"}, "pricing": _pricing_kimi_k3_api, "input_modalities": TEXT_IMAGE},
    # "kimi/k3-256k": {"model_name": "k3-256k", "protocol": "openai-responses", "channel": "kimi",
    #                  "reasoning": {"effort": "high"}, "pricing": _pricing_kimi_k3_api, "input_modalities": TEXT_IMAGE},
    # Kimi K2.8 Preview（2026-09-11）：Moonshot 将既有上游 ID kimi-for-coding 原位升级为
    # K2.8 Preview（上下文 256K→1M，新增 low/high/max 可调 thinking 档位，默认 max）。
    # 上游 ID 不变，网关只更新逻辑模型名；旧名 kimi/k2.7* 自本提交起不再暴露。
    # "kimi/k2.8": {"model_name": "kimi-for-coding", "protocol": "openai-responses", "channel": "kimi",
    #               "reasoning": {"effort": "max"}, "pricing": _pricing_kimi_k28_api, "input_modalities": TEXT_IMAGE},
    # "kimi/k2.8-highspeed": {"model_name": "kimi-for-coding-highspeed", "protocol": "openai-responses", "channel": "kimi",
    #                          "reasoning": {"effort": "max"}, "pricing": _pricing_kimi_k28_highspeed, "input_modalities": TEXT_IMAGE},
    # oc/dsv4f（opencode 通道，OpenCode Go 订阅）2026-09-19 取消订阅并申请退款，整体停用。
    #     oc/dsv4f 曾是 dsv4f 首选候选之一（闲时 ¥2.90/亿最便宜），订阅取消后请求会 401/InvalidSubscription。
    #     恢复订阅后需：候选列表加回 oc/dsv4f（dsv4f、dsv4f:none 两处）+ 恢复下述叶子定义、
    #     router.py RULES["oc"]、channel.py CHANNELS["opencode"]、MODEL_ALIASES["oc/flash"]、
    #     settings.py OPENCODE_BASE_URL、secrets.py OPENCODE_API_KEY。
    # "oc/dsv4f": {"model_name": "deepseek-v4.1-flash", "protocol": "openai-chat-completions", "channel": "opencode",
    #                "reasoning": {"enabled": True},
    #                "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_IMAGE},
    "or/dsv4f": {"model_name": "deepseek/deepseek-v4.1-flash-1017", "protocol": "openai-chat-completions", "_responses_protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 130000, "pricing": _pricing_dsv4f, "extra_body": {"provider": {"order": ["deepseek", "alibaba", "together", "primeintellect"], "allow_fallbacks": False}}, "input_modalities": TEXT_IMAGE},
    "flash:or": {"model_name": "google/gemini-3-flash-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "tools_mode": "gemini", "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "or/gemini-flash-latest": {"model_name": "~google/gemini-flash-latest", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "tools_mode": "gemini", "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "think:or": {"model_name": "google/gemini-3-flash-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "tools_mode": "gemini", "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "lite:or": {"model_name": "google/gemini-2.5-flash-lite", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "tools_mode": "gemini", "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "haiku": {"model_name": "anthropic/claude-haiku-5.5", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"effort": "none"}, "max_tokens": 128000, "pricing": _pricing_haiku, "pricing_cache_write_tokens": True, "input_modalities": TEXT_IMAGE},
    "lite-preview": {"model_name": "gemini-3.5-flash-lite", "protocol": "gemini", "reasoning": {"enabled": False}, "pricing": _pricing_lite_preview, "channel": "gemini", "input_modalities": TEXT_IMAGE},
    "lite-preview:or": {"model_name": "google/gemini-3.5-flash-lite", "protocol": "openai-chat-completions", "reasoning": {"effort": "minimal"}, "tools_mode": "gemini", "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "auto": {"model_name": "openrouter/auto", "protocol": "openai-chat-completions", "reasoning": {"enabled": True}, "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "dsv4f:none": {"model_name": "deepseek-v4.1-flash",
                   "candidates": ["or/dsv4f", "ds/flash"],  # oc/dsv4f 已停用（2026-09-19）
                   "reasoning": {"enabled": False, "effort": "none"},
                   "max_tokens": 384000, "pricing": _pricing_dsv4f},
    "dsv4f:max": {"model_name": "deepseek/deepseek-v4.1-flash", "protocol": "openai-chat-completions", "reasoning": {"effort": "max"}, "max_tokens": 384000, "pricing": _pricing_dsv4f, "extra_body": {"provider": {"only": ["deepseek"]}}, "channel": "openrouter", "input_modalities": TEXT_IMAGE},
    "ling": {"model_name": "inclusionai/ling-3.0-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": False}, "input_modalities": TEXT_ONLY},
    "glm53f": {"model_name": "z-ai/glm-5.3-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 131072, "pricing": _pricing_glm53f, "input_modalities": TEXT_IMAGE},
    "qwen38f": {"model_name": "qwen/qwen3.8-flash", "protocol": "openai-chat-completions", "channel": "openrouter", "reasoning": {"enabled": True}, "max_tokens": 131072, "pricing": _pricing_qwen38f, "input_modalities": TEXT_IMAGE},
    "spark": {"model_name": "meta/muse-spark-1.2-contributor", "protocol": "openai-chat-completions",
               "channel": "openrouter", "reasoning": {"enabled": True},
               "max_tokens": 384000, "pricing": _pricing_spark, "input_modalities": TEXT_IMAGE},
    # 2026-11-19 全量停用 oc。
    # "oc/spark": {"model_name": "muse-spark-1.3-contributor", "protocol": "openai-responses",
    #               "channel": "opencode", "reasoning": {"enabled": True},
    #               "max_tokens": 384000, "pricing": _pricing_spark, "input_modalities": TEXT_IMAGE},
    # requires_reasoning_echo：DeepSeek 原生 Responses 在 thinking 下要求每个工具轮次回传
    # reasoning，缺失即 400。原生透传路径不经过 build_responses_input，由
    # ResponsesRawRunner.prepare 依此声明补占位。见 docs/deepseek-reasoning-text-400-troubleshooting.md。
    "ds/flash": {"model_name": "deepseek-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "high"}, "requires_reasoning_echo": True, "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_IMAGE},
    "ds/flash:none": {"model_name": "deepseek-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "none"}, "requires_reasoning_echo": True, "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_IMAGE},
    "ds/flash:max": {"model_name": "deepseek-flash", "protocol": "openai-responses", "channel": "deepseek", "reasoning": {"effort": "max"}, "requires_reasoning_echo": True, "max_tokens": 384000, "pricing": _pricing_dsv4f, "input_modalities": TEXT_IMAGE},
    "flux-klein": {"openrouter_model_name": "black-forest-labs/flux.2-klein-4b", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter", "input_modalities": TEXT_IMAGE, "output_modalities": IMAGE_OUTPUT},
    "flux-pro": {"openrouter_model_name": "black-forest-labs/flux.2-pro", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter", "input_modalities": TEXT_IMAGE, "output_modalities": IMAGE_OUTPUT},
    "seedream": {"openrouter_model_name": "bytedance-seed/seedream-4.5", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter", "input_modalities": TEXT_IMAGE, "output_modalities": IMAGE_OUTPUT},
    "gemini-flash-image": {"openrouter_model_name": "google/gemini-2.5-flash-image", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter", "input_modalities": TEXT_IMAGE, "output_modalities": IMAGE_OUTPUT},
    "gemini-flash-image-2": {"openrouter_model_name": "google/gemini-3.1-flash-image-preview", "protocol": "openai-chat-completions", "reasoning": {"enabled": False}, "channel": "openrouter", "input_modalities": TEXT_IMAGE, "output_modalities": IMAGE_OUTPUT},
}

for _effort in LUNA_EFFORTS:
    MODEL_CONFIGS[f"luna:{_effort}"] = {
        "model_name": LUNA_MODEL_NAME,
        "candidates": [f"codex-jyjcx/luna:{_effort}", f"or/luna:{_effort}"],
        "reasoning": {"effort": _luna_effort(_effort)},
        "pricing": _pricing_luna,
    }
MODEL_CONFIGS["luna"] = {
    "model_name": LUNA_MODEL_NAME,
    "candidates": ["codex-jyjcx/luna", "or/luna"],
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_luna,
}

for _effort in LUNA_EFFORTS:
    MODEL_CONFIGS[f"or/luna:{_effort}"] = _luna_config("openrouter", _effort, "openai-responses")
MODEL_CONFIGS["or/luna"] = _luna_config("openrouter", "medium", "openai-responses")
# 2026-11-19 全量停用 rawchat / aicodemirror：terra / sol / aicm 系列叶子一并注释。
# 恢复时需：取消注释定价函数、下述叶子、CHANNELS 的 rawchat/aicodemirror、
# router.RULES 的 rawchat/aicm 前缀、rawchat/* 别名与 secrets 凭据。
# for _effort in ("none", "minimal", "low", "medium", "high"):
#     MODEL_CONFIGS[f"terra:{_effort}"] = {
#         "model_name": "gpt-5.6-terra",
#         "protocol": "openai-responses",
#         "channel": "rawchat",
#         "reasoning": {"effort": _effort},
#         "pricing": _pricing_terra,
#     }
# MODEL_CONFIGS["terra"] = {
#     "model_name": "gpt-5.6-terra",
#     "protocol": "openai-responses",
#     "channel": "aicodemirror",
#     "reasoning": {"effort": "medium"},
#     "pricing": _pricing_terra,
# }
# aicodemirror 上游（OpenAI Responses 协议），与 rawchat 同族，按 effort 分档。
# 通过 jyj.cx/aicm/terra 或 aicm/terra 使用（见 chat.py _route_request）。
# for _effort in ("none", "minimal", "low", "medium", "high"):
#     MODEL_CONFIGS[f"aicm/terra:{_effort}"] = {
#         "model_name": "gpt-5.6-terra",
#         "protocol": "openai-responses",
#         "channel": "aicodemirror",
#         "reasoning": {"effort": _effort},
#         "pricing": _pricing_terra,
#     }
# MODEL_CONFIGS["aicm/terra"] = {
#     "model_name": "gpt-5.6-terra",
#     "protocol": "openai-responses",
#     "channel": "aicodemirror",
#     "reasoning": {"effort": "medium"},
#     "pricing": _pricing_terra,
# }
# for _effort in ("none", "minimal", "low", "medium", "high"):
#     MODEL_CONFIGS[f"sol:{_effort}"] = {
#         "model_name": "gpt-5.6-sol",
#         "protocol": "openai-responses",
#         "channel": "rawchat",
#         "reasoning": {"effort": _effort},
#         "pricing": _pricing_sol,
#     }
# MODEL_CONFIGS["sol"] = {
#     "model_name": "gpt-5.6-sol",
#     "protocol": "openai-responses",
#     "channel": "aicodemirror",
#     "reasoning": {"effort": "medium"},
#     "pricing": _pricing_sol,
# }
# aicodemirror 上游的 Sol（默认档），与 aicm/terra 同族。
# for _effort in ("none", "minimal", "low", "medium", "high"):
#     MODEL_CONFIGS[f"aicm/sol:{_effort}"] = {
#         "model_name": "gpt-5.6-sol",
#     "protocol": "openai-responses",
#     "channel": "aicodemirror",
#     "reasoning": {"effort": "medium"},
#     "pricing": _pricing_sol,
# }

# Codex 账户模型：每个账号直接绑定凭证文件；凭证刷新由 CXA 负责。
def _add_codex_luna_account(account: str) -> None:
    for suffix, service_tier, pricing in (
        ("luna", None, _pricing_luna),
        ("luna-fast", "priority", _pricing_luna_fast),
    ):
        for effort in LUNA_EFFORTS:
            config = {
                "model_name": LUNA_MODEL_NAME,
                "protocol": "openai-responses",
                "channel": account,
                "reasoning": {"effort": _luna_effort(effort)},
                "pricing": pricing,
            }
            if service_tier:
                config["service_tier"] = service_tier
            MODEL_CONFIGS[f"{account}/{suffix}:{effort}"] = config
        MODEL_CONFIGS[f"{account}/{suffix}"] = MODEL_CONFIGS[
            f"{account}/{suffix}:medium"
        ].copy()


for _account in ("codex-current", "codex-jyjcx", "codex-zdevin"):
    _add_codex_luna_account(_account)

# 通用 codex 名称固定指向当前活动凭证；账号专属名称则直达各自文件。
for _effort in LUNA_EFFORTS:
    for _suffix in ("luna", "luna-fast"):
        MODEL_CONFIGS[f"codex/{_suffix}:{_effort}"] = {
            "model_name": LUNA_MODEL_NAME,
            "candidates": [f"codex-current/{_suffix}:{_effort}"],
            "reasoning": {"effort": _luna_effort(_effort)},
            "pricing": _pricing_luna_fast if _suffix == "luna-fast" else _pricing_luna,
        }
MODEL_CONFIGS["codex/luna"] = MODEL_CONFIGS["codex/luna:medium"].copy()
MODEL_CONFIGS["codex/luna-fast"] = MODEL_CONFIGS["codex/luna-fast:medium"].copy()
# codex-cpa 模型：经本地 CPA（CLIProxyAPI 宿主机数据面 8034，容器内 8317）消费订阅——等价于
# 「/v1 交给 CPA Responses 后端处理」。与内建 codex channel（官方 OAuth 直连）并列，
# 账号/订阅由 CPA 侧管理，网关按普通上游对接（鉴权/日志/路由能力照常）。
for _effort in LUNA_EFFORTS:
    MODEL_CONFIGS[f"codex-cpa/luna:{_effort}"] = {
        "model_name": LUNA_MODEL_NAME,
        "protocol": "openai-responses",
        "channel": "cpa",
        "reasoning": {"effort": _luna_effort(_effort)},
        "pricing": _pricing_luna,
    }
MODEL_CONFIGS["codex-cpa/luna"] = {
    "model_name": LUNA_MODEL_NAME,
    "protocol": "openai-responses",
    "channel": "cpa",
    "reasoning": {"effort": "medium"},
    "pricing": _pricing_luna,
}
# 2026-11-19 全量停用 aicm：aicm/sol 默认档叶子一并注释。
# MODEL_CONFIGS["aicm/sol"] = {
#     "model_name": "gpt-5.6-sol",
#     "protocol": "openai-responses",
#     "channel": "aicodemirror",
#     "reasoning": {"effort": "medium"},
#     "pricing": _pricing_sol,
# }

# Images API 模型（openai-images 协议，Codex 原生图像直连契约）。
# Codex 客户端把 image_gen.imagegen 落成客户端侧 POST {base_url}/images/generations|edits。
# 模型线：2.6 Sunburst（精细/编辑）、2.6 Flare（快速迭代）。
# 1-mini 因即将下线（官方 Deprecated，2026-12-01）不纳入；旧 gpt-image-2 亦已移除。
# 注意 Codex 内置 image_gen 工具写死 gpt-image-2，因此内置工具走本网关会 404，
# 图像调用应由我们自己的 tool 显式指定模型。
IMAGE_MODEL_NAMES = ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare")
for _account in ("codex-current", "codex-jyjcx", "codex-zdevin"):
    for _image_model in IMAGE_MODEL_NAMES:
        MODEL_CONFIGS[f"{_account}/{_image_model}"] = {
            "model_name": _image_model,
            "protocol": "openai-images",
            "channel": _account,
            "input_modalities": TEXT_IMAGE,
            "output_modalities": IMAGE_ONLY,
        }
for _image_model in IMAGE_MODEL_NAMES:
    MODEL_CONFIGS[_image_model] = {
        "model_name": _image_model,
        "candidates": [
            f"codex-current/{_image_model}",
            f"codex-jyjcx/{_image_model}",
            f"codex-zdevin/{_image_model}",
        ],
        "input_modalities": TEXT_IMAGE,
        "output_modalities": IMAGE_ONLY,
    }
    MODEL_ALIASES[f"codex/{_image_model}"] = _image_model
    MODEL_ALIASES[f"openai/{_image_model}"] = _image_model

# 「双 Codex 面」：/codex 为网关原生 Codex 面，其模型集合由此白名单决定。
# Codex 客户端从 ``{base_url}/models`` 拉可切换模型，故 base_url 指向 /codex 时，
# 此列表即「Codex 能切哪些模型」。只收录经 /v1/responses 实测可用、适合编码 agent
# 的模型；上游故障（terra/sol/aicm → 401）与非工具型（lite/think → 500）不收录。
CODEX_MODEL_SLUGS = [
    "dsv4f", "dsv4f:none", "dsv4f:max", "kilo",
    # 2026-11-19 全量停用 ark：ark/dsv4f 从 Codex 白名单移除。
    # "ark/dsv4f",
    # 2026-11-19 全量停用 kimi：kimi/* 从 Codex 白名单移除。
    # "kimi/k3", "kimi/k3-256k", "kimi/k2.8", "kimi/k2.8-fast", "kimi/k2.8-highspeed",
    "glm53f", "qwen38f", "ling", "spark", "flash", "gemini-flash",
    "luna:none", "luna:low", "luna:medium", "luna:high", "luna:xhigh", "luna:max",
    "luna-fast:none", "luna-fast:low", "luna-fast:medium", "luna-fast:high", "luna-fast:xhigh", "luna-fast:max",
    "or/luna", "codex-cpa/luna",
    "codex/luna", "codex/luna-fast",
    "codex-current/luna", "codex-current/luna-fast", "codex-current/luna-fast:max",
    "codex-jyjcx/luna", "codex-jyjcx/luna-fast",
    "codex-zdevin/luna", "codex-zdevin/luna-fast",
]
for _cm in CODEX_MODEL_SLUGS:
    if _cm not in MODEL_CONFIGS and _cm not in MODEL_ALIASES:
        raise ValueError(f"CODEX_MODEL_SLUGS 含未注册模型: {_cm}")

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

# GPT-6 Luna 与 GPT-5.6 terra/sol 原生多模态：按上游 model_name 统一补齐声明，
# 一次覆盖 luna/terra/sol 及其 codex / codex-cpa / aicm / or / rawchat 各通道的 :effort 变体。
# 按 model_name 末段匹配，兼容 OpenRouter 通道带厂商前缀的写法（如 openai/gpt-6-luna）。
for _mk, _cfg in MODEL_CONFIGS.items():
    if str(_cfg.get("model_name") or "").rsplit("/", 1)[-1] in (LUNA_MODEL_NAME, "gpt-5.6-terra", "gpt-5.6-sol"):
        _cfg.setdefault("input_modalities", TEXT_IMAGE)

# 出口策略落地：OpenRouter 叶子显式写代理地址（None 在 responses 协议里等于直连，
# 所以这里给具体 URL 而不是留空）。显式写了 proxy 的叶子不覆盖。
for _mk, _cfg in MODEL_CONFIGS.items():
    if _cfg.get("channel") != "openrouter" or "proxy" in _cfg:
        continue
    _cfg["proxy"] = model_proxy(_cfg.get("model_name", ""))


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


# 启动校验：模型路由候选必须是已注册叶子模型；叶子必须显式声明通道。

# 启动校验（PROP-070）：叶子（无 candidates）必须显式通道——channel 引用、内联 base_url/api_key，二选一，
# 否则靠协议默认兜底。显式化原则：不依赖兜底（新增模型若漏写会在此启动即报错，而非默默打错目标）。
for _mk, _cfg in MODEL_CONFIGS.items():
    if "candidates" in _cfg:
        for _candidate in _cfg["candidates"]:
            _candidate_cfg = MODEL_CONFIGS.get(_candidate)
            if not _candidate_cfg or "candidates" in _candidate_cfg:
                raise ValueError(f"MODEL_CONFIGS[{_mk}] 候选 {_candidate} 必须是已注册叶子模型")
        continue  # 路由模型通过候选叶子选择，不需要自身通道
    _has_channel = "channel" in _cfg
    _has_inline = "base_url" in _cfg and "api_key" in _cfg
    if not (_has_channel or _has_inline):
        raise ValueError(
            f"MODEL_CONFIGS[{_mk}] 叶子模型未显式通道（缺 channel 或 base_url/api_key），"
            f"请补 channel 引用或内联通道，勿依赖协议默认：{_cfg}"
        )
