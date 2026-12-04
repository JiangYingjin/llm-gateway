"""模型配置的唯一真值：端点、路由、变体、别名。

- 端点（Endpoint）：一次真实的 HTTP 请求。
- 路由（Route）：只做选择，`schedule`（有序时段表）或 `view`（从父路由投影）。
- 变体（Variant）：请求期修饰（reasoning effort）。
- 别名（Alias）：兼容名，不新增实体。

`settings.py` 仍然保留定价函数与常量；本模块在导入时把旧 `MODEL_CONFIGS`
物化成兼容视图，供日志元信息、测试和过渡期代码使用。新解析路径只读本模块。
"""
from __future__ import annotations

from .settings import (
    TEXT_IMAGE, TEXT_ONLY, IMAGE_ONLY, IMAGE_OUTPUT, model_proxy,
    _pricing_dsv4f, _pricing_flash, _pricing_lite, _pricing_lite_preview,
    _pricing_glm53f, _pricing_qwen38f, _pricing_spark, _pricing_haiku,
    _pricing_gemini_flash, _pricing_gemini_neon, _pricing_luna, _pricing_luna_fast,
    _pricing_terra, _pricing_terra_fast, _pricing_claude_sonnet,
)

# ── 端点 ──────────────────────────────────────────────────────────────
ENDPOINTS: dict[str, dict] = {}

# luna 家族：一个账号一个端点，effort 由变体覆盖，不再为每档复制条目。
_LUNA = dict(
    model_name="gpt-6-luna", protocol="openai-responses",
    reasoning={"effort": "max"}, input_modalities=TEXT_IMAGE,
    pricing=_pricing_luna, family="luna", variants=True,
)
_LUNA_FAST = dict(
    _LUNA, service_tier="priority",
    pricing=_pricing_luna_fast, family="luna-fast",
)
for _acct in ("codex-current", "codex-jyjcx", "codex-zdevin"):
    ENDPOINTS[f"{_acct}/luna"] = dict(_LUNA, channel=_acct)
    ENDPOINTS[f"{_acct}/luna-fast"] = dict(_LUNA_FAST, channel=_acct)
ENDPOINTS["codex-cpa/luna"] = dict(_LUNA, channel="cpa")
ENDPOINTS["or/luna"] = dict(
    _LUNA, channel="openrouter", model_name="openai/gpt-6-luna", max_tokens=128000,
)

# terra 家族（2026-11-22）：全部走 Codex OAuth 通道，模型名 gpt-6.1-terra。
# 与 luna 同构：一个账号一个端点，Fast = service_tier=priority，effort 由变体覆盖。
_TERRA = dict(
    model_name="gpt-6.1-terra", protocol="openai-responses",
    reasoning={"effort": "medium"}, input_modalities=TEXT_IMAGE,
    pricing=_pricing_terra, family="terra", variants=True,
)
_TERRA_FAST = dict(
    _TERRA, service_tier="priority", pricing=_pricing_terra_fast,
    family="terra-fast",
)
for _acct in ("codex-current", "codex-jyjcx", "codex-zdevin"):
    ENDPOINTS[f"{_acct}/terra"] = dict(_TERRA, channel=_acct)
    ENDPOINTS[f"{_acct}/terra-fast"] = dict(_TERRA_FAST, channel=_acct)

# DeepSeek V4.1 Flash：dsf 主路由的五个 OR 叶子。OpenRouter 的各家 provider 是内部端点。
_DSF = dict(
    model_name="deepseek/deepseek-v4.1-flash-1017",
    protocol="openai-chat-completions", _responses_protocol="openai-chat-completions",
    channel="openrouter", reasoning={"enabled": True},
    input_modalities=TEXT_IMAGE, pricing=_pricing_dsv4f,
    family="dsf", variants=True, internal=True,
)
# Pearl：fp8 档已从 OpenRouter 下线（2026-12-03 实测 404），仅存 fp4，故改钉 fp4；
# 不占路由位，保留端点供按名调用。
ENDPOINTS["or-pearl/dsf"] = dict(_DSF, provider_order=["pearl-research/fp4"], max_tokens=943718)
ENDPOINTS["or-di/dsf"] = dict(_DSF, provider_order=["deepinfra/fp8"], max_tokens=393216)
ENDPOINTS["or-pi/dsf"] = dict(_DSF, provider="primeintellect", max_tokens=131072)
# Pareto Inference：与 Pearl/DI 同构，钉 fp8 量化档。上游实测 $0.075/$0.3 每 M token，
# 约为 Prime Intellect 的 1/4；max_completion_tokens 与 PI 同为 131072。
ENDPOINTS["or-pareto/dsf"] = dict(_DSF, provider_order=["pareto-inference/fp8"], max_tokens=131072)
# Particle AI（2026-12-04）：OpenRouter tag `particle-ai/us`，标准档（非 flex/priority），
# $0.05/$0.9 每 M token、cache read $0.003/M，上下文 1M、max_completion 943718。
# 仅注册端点、不进 dsf 主链，供按名调用与后续实测。
ENDPOINTS["or-particle/dsf"] = dict(_DSF, provider_order=["particle-ai/us"], max_tokens=943718)
# DoubleWord（2026-12-05）：OpenRouter tag `doubleword/fp8`，$0.15/$0.6、cache read $0.003/M，
# 平台分位综合分第一（TTFT p90 0.92s / TPS p90 95，¥4.96/亿重放），但尚无生产样本；
# 仅注册端点供按名调用与后续灰度，暂不进主链。
ENDPOINTS["or-dw/dsf"] = dict(_DSF, provider_order=["doubleword/fp8"], max_tokens=393216)
# Cohere（2026-12-05）：OR tag `cohere/fp8`，$0.045/$0.27、cache read $0.0025/M，
# 1M ctx、max_completion 384k；280k 探针 3.27s/223、缓存 2/3。先作为 bg 后台链首位，
# 按 500 条生产样本验收缓存与稳定性后再决定是否升入交互链。
ENDPOINTS["or-cohere/dsf"] = dict(_DSF, provider_order=["cohere/fp8"], max_tokens=384000)
ENDPOINTS["or-ali/dsf"] = dict(_DSF, provider="alibaba", max_tokens=393216)
ENDPOINTS["ds/flash"] = dict(
    model_name="deepseek-flash", protocol="openai-responses", channel="deepseek",
    reasoning={"effort": "high"}, requires_reasoning_echo=True,
    max_tokens=384000, pricing=_pricing_dsv4f, input_modalities=TEXT_IMAGE,
    family="dsf", variants=True,
)

# Gemini 家族：官方通道与 OpenRouter 通道各一个端点。
_GEMINI_FLASH = dict(model_name="gemini-3-flash-preview", protocol="gemini",
                     input_modalities=TEXT_IMAGE, family="flash")
ENDPOINTS["flash"] = dict(_GEMINI_FLASH, channel="gemini", reasoning={"enabled": False},
                          pricing=_pricing_flash)
ENDPOINTS["think"] = dict(_GEMINI_FLASH, channel="gemini", reasoning={"enabled": True},
                          pricing=_pricing_flash, family="think")
ENDPOINTS["lite"] = dict(model_name="gemini-flash-lite-latest", protocol="gemini",
                         channel="gemini", reasoning={"enabled": False},
                         pricing=_pricing_lite, input_modalities=TEXT_IMAGE, family="lite")
ENDPOINTS["lite-preview"] = dict(model_name="gemini-3.5-flash-lite", protocol="gemini",
                                 channel="gemini", reasoning={"enabled": False},
                                 pricing=_pricing_lite_preview, input_modalities=TEXT_IMAGE,
                                 family="lite-preview")
_OR_GEMINI = dict(protocol="openai-chat-completions", channel="openrouter",
                  tools_mode="gemini", input_modalities=TEXT_IMAGE)
ENDPOINTS["or/flash"] = dict(_OR_GEMINI, model_name="google/gemini-3-flash-preview",
                             reasoning={"enabled": False}, family="flash")
ENDPOINTS["or/think"] = dict(_OR_GEMINI, model_name="google/gemini-3-flash-preview",
                             reasoning={"enabled": True}, family="think")
ENDPOINTS["or/lite"] = dict(_OR_GEMINI, model_name="google/gemini-2.5-flash-lite",
                            reasoning={"enabled": False}, family="lite")
ENDPOINTS["or/lite-preview"] = dict(_OR_GEMINI, model_name="google/gemini-3.5-flash-lite",
                                    reasoning={"effort": "minimal"}, family="lite-preview")
ENDPOINTS["or/gemini-flash-latest"] = dict(_OR_GEMINI, model_name="~google/gemini-flash-latest",
                                           reasoning={"enabled": False}, family="gemini-flash-latest")
ENDPOINTS["google-csjiangyj/gemini-3.8-flash:high"] = dict(
    model_name="gemini-3.8-flash-high", protocol="openai-responses", channel="cpa",
    max_tokens=65536, pricing=_pricing_gemini_flash, input_modalities=TEXT_IMAGE,
    family="gemini-3.8-flash",
)
# Gemini 4 Neon（2026-11-27）：CPA 目录只暴露 xhigh 档；上游按 CLI 版 UA 放行，
# 依赖 auth 文件的 headers.User-Agent（见 docs/llm-gateway/antigravity-cliproxyapi-mihomo.md）。
ENDPOINTS["google-csjiangyj/gemini-4-neon:xhigh"] = dict(
    model_name="gemini-4-neon-xhigh", protocol="openai-responses", channel="cpa",
    max_tokens=65536, pricing=_pricing_gemini_neon, input_modalities=TEXT_IMAGE,
    family="gemini-4-neon",
)
# Antigravity Claude Sonnet 5.5（2026-11-27）：CPA 目录只暴露 high 档；走第三方
# Claude/GPT 配额组，与 Gemini 组隔离（见 auth 文件的 UA pin）。
ENDPOINTS["google-csjiangyj/claude-sonnet-5.5:high"] = dict(
    model_name="claude-sonnet-5-5-high", protocol="openai-responses", channel="cpa",
    max_tokens=128000, pricing=_pricing_claude_sonnet, input_modalities=TEXT_IMAGE,
    family="claude-sonnet-5.5",
)
# Antigravity 直连（绕过 CPA，2026-11-27）：gemini-internal 协议 + antigravity 通道。
# 灰度入口 neon-direct；验证稳定后再切主链路。
ENDPOINTS["antigravity/gemini-4-neon:xhigh"] = dict(
    model_name="gemini-4-neon-xhigh", protocol="gemini-internal", channel="antigravity",
    max_tokens=65536, pricing=_pricing_gemini_neon, input_modalities=TEXT_IMAGE,
    family="gemini-4-neon",
)
# 直连链路的低成本冒烟端点（flash），用于端到端与工具链路验证。
ENDPOINTS["antigravity/gemini-3-flash"] = dict(
    model_name="gemini-3-flash", protocol="gemini-internal", channel="antigravity",
    max_tokens=65536, pricing=_pricing_gemini_flash, input_modalities=TEXT_IMAGE,
    family="gemini-3-flash",
)
# 同模型 CPA 对照端点（A/B 用），验证直连 + gzip 的净收益。
ENDPOINTS["google-csjiangyj/gemini-3-flash"] = dict(
    model_name="gemini-3-flash", protocol="openai-responses", channel="cpa",
    max_tokens=65536, pricing=_pricing_gemini_flash, input_modalities=TEXT_IMAGE,
    family="gemini-3-flash",
)

# OpenRouter 通用模型
ENDPOINTS["haiku"] = dict(model_name="anthropic/claude-haiku-5.5",
                          protocol="openai-chat-completions", channel="openrouter",
                          reasoning={"effort": "none"}, max_tokens=128000,
                          pricing=_pricing_haiku, pricing_cache_write_tokens=True,
                          input_modalities=TEXT_IMAGE, family="haiku")
ENDPOINTS["ling"] = dict(model_name="inclusionai/ling-3.0-flash",
                         protocol="openai-chat-completions", channel="openrouter",
                         reasoning={"enabled": False}, input_modalities=TEXT_ONLY, family="ling")
ENDPOINTS["glm53f"] = dict(model_name="z-ai/glm-5.3-flash", protocol="openai-chat-completions",
                           channel="openrouter", reasoning={"enabled": True}, max_tokens=131072,
                           pricing=_pricing_glm53f, input_modalities=TEXT_IMAGE, family="glm53f")
ENDPOINTS["qwen38f"] = dict(model_name="qwen/qwen3.8-flash", protocol="openai-chat-completions",
                            channel="openrouter", reasoning={"enabled": True}, max_tokens=131072,
                            pricing=_pricing_qwen38f, input_modalities=TEXT_IMAGE, family="qwen38f")
ENDPOINTS["spark"] = dict(model_name="meta/muse-spark-1.2-contributor",
                          protocol="openai-chat-completions", channel="openrouter",
                          reasoning={"enabled": True}, max_tokens=384000,
                          pricing=_pricing_spark, input_modalities=TEXT_IMAGE, family="spark")

# OpenRouter 图像生成模型
for _nick, _upstream in (
    ("flux-klein", "black-forest-labs/flux.2-klein-4b"),
    ("flux-pro", "black-forest-labs/flux.2-pro"),
    ("seedream", "bytedance-seed/seedream-4.5"),
    ("gemini-flash-image", "google/gemini-2.5-flash-image"),
    ("gemini-flash-image-2", "google/gemini-3.1-flash-image-preview"),
):
    ENDPOINTS[_nick] = dict(openrouter_model_name=_upstream,
                            protocol="openai-chat-completions", channel="openrouter",
                            reasoning={"enabled": False}, input_modalities=TEXT_IMAGE,
                            output_modalities=IMAGE_OUTPUT, family=_nick)

# Codex Images API 端点
for _acct in ("codex-current", "codex-jyjcx", "codex-zdevin"):
    for _model in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare"):
        ENDPOINTS[f"{_acct}/{_model}"] = dict(
            model_name=_model, protocol="openai-images", channel=_acct,
            input_modalities=TEXT_IMAGE, output_modalities=IMAGE_ONLY, family=_model,
        )

# ── 路由 ──────────────────────────────────────────────────────────────
ROUTES: dict[str, dict] = {
    # dsf 是唯一真值：完整顺序、时段、手动覆盖都只改这里。
    "dsf": {
        # 2026-11-27：Alibaba 峰时涨价 100%（$0.18/$0.0036/$0.72 ≈ ¥6.2/亿），谷时不变
        # （UTC 14–24 = 北京 22:00–08:00，$0.09/$0.0018/$0.36 ≈ ¥3.1/亿）。同日 antdigital
        # 端点下线（路由到它直接 "No endpoints found"），PI 二次涨价至 ¥8.59/亿。
        # 用户选择全天 Ali（速度优先：实测整轮 3.36s，次优 Pearl 5.19s / DI 5.38s）；
        # Pearl、DI 作兜底，去掉死端点 or-ant 与最贵档 or-pi。
        # 2026-12-03：Pearl 的 fp8 档已下线（404），antdigital 上游整体移除（or-ant 端点删除）。
        # 新兜底链为 DI → Pareto；实测代码任务三轮均值 Ali 2.4s / DI 2.6s / Pareto 4.0s，
        # 三家输出等价。Pareto 价格 $0.075/$0.3 per M，与 DI 持平、约为 Ali 的 40%。
        # 2026-12-05：按 Ali 峰谷与自有流量分布（峰 56%/谷 44%）分时段：
        #   白天 08:00–22:00（Ali 峰价 ≈¥6.0/亿）→ Particle 标准档打头（≈¥4.5/亿、TPS 559），
        #     Ali 第 2 兜底（已积累 2.4 万条）；夜间 22:00–08:00（Ali 谷价 ≈¥3.0/亿）→ Ali 打头，
        #     Particle 第 2（仅快 0.35s/请求但贵 51%）；DI 保留第 3 位低价兜底。
        # 依据：docs/llm/upstream-selection/2026-12-05-percentile-ranking-and-dual-win-upstreams.md
        "schedule": {
            "_default":    ["or-particle/dsf", "or-ali/dsf", "or-di/dsf", "ds/flash"],
            "22:00-08:00": ["or-ali/dsf", "or-particle/dsf", "or-di/dsf", "ds/flash"],
        },
        "variants": True,
    },
    # or/dsf 是投影：取 dsf 当前槽位的 OpenRouter 端点，保持原顺序。
    "or/dsf": {"derived_from": "dsf", "where": {"channel": "openrouter"}},
    # bg（2026-12-05）：后台长任务专用入口，与前台 main/dsf 分离。
    # 目标是最低成本而非首字延迟：Cohere 打头（¥2.73/亿），DI 与 Ali 逐级兜底。
    # 不按时段切：长任务常跨时段，固定 provider 才能保住前缀缓存。
    # 阶段 2：Cohere 通过 500 条生产样本验收（成功率 ≥99%、缓存 ≥95%）后再决定是否调整。
    "bg": {
        "schedule": {
            "_default": ["or-cohere/dsf", "or-di/dsf", "or-ali/dsf", "ds/flash"],
        },
        "variants": True,
    },
    "luna": {"schedule": {"_default": ["codex-jyjcx/luna", "or/luna"]}, "variants": True},
    "codex/luna": {"schedule": {"_default": ["codex-current/luna"]}, "variants": True},
    "codex/luna-fast": {"schedule": {"_default": ["codex-current/luna-fast"]}, "variants": True},
    "terra": {"schedule": {"_default": ["codex-jyjcx/terra"]}, "variants": True},
    "codex/terra": {"schedule": {"_default": ["codex-current/terra"]}, "variants": True},
    "codex/terra-fast": {"schedule": {"_default": ["codex-current/terra-fast"]}, "variants": True},
    "gpt-image-2.6-flare": {"schedule": {"_default": [
        "codex-current/gpt-image-2.6-flare", "codex-jyjcx/gpt-image-2.6-flare",
        "codex-zdevin/gpt-image-2.6-flare"]}},
    "gpt-image-2.6-sunburst": {"schedule": {"_default": [
        "codex-current/gpt-image-2.6-sunburst", "codex-jyjcx/gpt-image-2.6-sunburst",
        "codex-zdevin/gpt-image-2.6-sunburst"]}},
}

# ── 变体 ──────────────────────────────────────────────────────────────
# 只有 reasoning effort；`:or` 之类的历史后缀不是变体，走别名。
VARIANTS: dict[str, dict] = {
    "none":    {"reasoning": {"effort": "none"}},
    "minimal": {"reasoning": {"effort": "low"}},
    "low":     {"reasoning": {"effort": "low"}},
    "medium":  {"reasoning": {"effort": "medium"}},
    "high":    {"reasoning": {"effort": "high"}},
    "xhigh":   {"reasoning": {"effort": "xhigh"}},
    "max":     {"reasoning": {"effort": "max"}},
}

# ── 别名 ──────────────────────────────────────────────────────────────
ALIASES: dict[str, str] = {
    "ds/f": "ds/flash",
    "dsv4f": "dsf",
    # 统一默认模型入口：main 是“主模型”别名，不绑定任何客户端框架。
    # 2026-11-22 起取代 kilo；auto 保留给未来的真实自动路由，不再指向固定模型。
    "main": "dsf",
    "or/dsv4f": "or/dsf",
    "luna-fast": "codex/luna-fast",
    "terra-fast": "codex/terra-fast",
    # `:or` 历史命名 → `or/` 规范名
    "flash:or": "or/flash",
    "think:or": "or/think",
    "lite:or": "or/lite",
    "lite-preview:or": "or/lite-preview",
    # Antigravity Gemini 3.8 Flash 链路
    "gemini-flash": "gemini-3.8-flash",
    "gemini-3.8-flash": "google/gemini-3.8-flash",
    "google/gemini-3.8-flash": "google-csjiangyj/gemini-3.8-flash",
    "google-csjiangyj/gemini-3.8-flash": "google-csjiangyj/gemini-3.8-flash:high",
    # Antigravity Gemini 4 Neon 链路（CPA 只有 xhigh 档）
    "neon": "gemini-4-neon",
    "gemini-4-neon": "google-csjiangyj/gemini-4-neon",
    "google/gemini-4-neon": "google-csjiangyj/gemini-4-neon",
    "google-csjiangyj/gemini-4-neon": "google-csjiangyj/gemini-4-neon:xhigh",
    # Antigravity Claude Sonnet 5.5（CPA 只有 high 档）
    "sonnet": "google-csjiangyj/claude-sonnet-5.5:high",
    "claude-sonnet": "google-csjiangyj/claude-sonnet-5.5:high",
    "claude-sonnet-5.5": "google-csjiangyj/claude-sonnet-5.5:high",
    # Antigravity 直连灰度入口（gemini-internal 协议，绕过 CPA）
    "neon-direct": "antigravity/gemini-4-neon",
    "antigravity/gemini-4-neon": "antigravity/gemini-4-neon:xhigh",
    # 短名
    "glmf": "glm53f",
    "qwenf": "qwen38f",
    # 图像兼容名
    "nano-banano": "gemini-flash-image",
    "nano-banano-2": "gemini-flash-image-2",
    "nano-banana": "gemini-flash-image",
    "nano-banana-2": "gemini-flash-image-2",
    "gpt-image-2": "gpt-image-2.6-flare",
    "gpt-image-2-codex": "gpt-image-2.6-flare",
    "codex/gpt-image-2": "gpt-image-2.6-flare",
    "openai/gpt-image-2": "gpt-image-2.6-flare",
    "codex/gpt-image-2.6-flare": "gpt-image-2.6-flare",
    "codex/gpt-image-2.6-sunburst": "gpt-image-2.6-sunburst",
    "openai/gpt-image-2.6-flare": "gpt-image-2.6-flare",
    "openai/gpt-image-2.6-sunburst": "gpt-image-2.6-sunburst",
}


# Codex 面可切换模型白名单（`/codex/models`）。变体名由 resolver 解析，不需要单独建节点。
CODEX_MODEL_SLUGS = [
    "main", "bg", "dsv4f", "dsv4f:none", "dsv4f:max",
    "glm53f", "qwen38f", "ling", "spark", "flash", "gemini-flash",
    "luna:none", "luna:low", "luna:medium", "luna:high", "luna:xhigh", "luna:max",
    "luna-fast:none", "luna-fast:low", "luna-fast:medium", "luna-fast:high",
    "luna-fast:xhigh", "luna-fast:max",
    "or/luna", "codex-cpa/luna",
    "codex/luna", "codex/luna-fast",
    "codex-current/luna", "codex-current/luna-fast", "codex-current/luna-fast:max",
    "codex-jyjcx/luna", "codex-jyjcx/luna-fast",
    "codex-zdevin/luna", "codex-zdevin/luna-fast",
    "terra", "terra:none", "terra:low", "terra:medium", "terra:high", "terra:xhigh", "terra:max",
    "terra-fast:none", "terra-fast:low", "terra-fast:medium", "terra-fast:high",
    "terra-fast:xhigh", "terra-fast:max",
    "codex/terra", "codex/terra-fast",
    "codex-current/terra", "codex-current/terra-fast", "codex-current/terra-fast:max",
    "codex-jyjcx/terra", "codex-jyjcx/terra-fast",
    "codex-zdevin/terra", "codex-zdevin/terra-fast",
]


# ── 基础工具 ──────────────────────────────────────────────────────────
def resolve_alias(name: str, max_depth: int = 10) -> str:
    seen = set()
    while name in ALIASES and name not in seen and max_depth > 0:
        seen.add(name)
        name = ALIASES[name]
        max_depth -= 1
    return name


def matches(endpoint: dict, where: dict) -> bool:
    for key, expected in where.items():
        if endpoint.get(key) != expected:
            return False
    return True


def schedule_of(route_name: str, route: dict) -> dict:
    """路由的时段表；运行时覆盖优先（由 dynamic_config 在调用前处理）。"""
    return route.get("schedule") or {}


def view_names(route: dict, now: str | None = None) -> list[str]:
    parent = ROUTES[route["derived_from"]]
    names = schedule_of(route["derived_from"], parent).get("_default", [])
    return [n for n in names if matches(ENDPOINTS[n], route["where"])]


def endpoints_of_channel(channel: str) -> list[str]:
    return [name for name, ep in ENDPOINTS.items() if ep.get("channel") == channel]


def public_model_names() -> list[str]:
    names = [n for n, ep in ENDPOINTS.items() if not ep.get("internal")]
    names += list(ROUTES)
    names += list(ALIASES)
    seen, out = set(), []
    for name in names:
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def _legacy_cfg(ep: dict) -> dict:
    out = {k: v for k, v in ep.items() if k not in ("provider", "family", "variants")}
    if out.get("channel") == "openrouter" and "proxy" not in out:
        out["proxy"] = model_proxy(out.get("model_name") or out.get("openrouter_model_name") or "")
    return out


def _overlay(cfg: dict, overlay: dict) -> dict:
    out = dict(cfg)
    if "reasoning" in overlay:
        out["reasoning"] = dict(overlay["reasoning"])
    return out


def _union_modalities(names: list[str], field: str, default: tuple) -> list:
    out: list = []
    for n in names:
        for m in ENDPOINTS[n].get(field) or default:
            if m not in out:
                out.append(m)
    return out or list(default)


def legacy_model_configs() -> dict[str, dict]:
    """物化旧 `MODEL_CONFIGS` 视图，兼容元信息/测试/过渡期代码。"""
    out: dict[str, dict] = {}
    for name, ep in ENDPOINTS.items():
        cfg = _legacy_cfg(ep)
        out[name] = cfg
        if ep.get("variants"):
            for variant, overlay in VARIANTS.items():
                out[f"{name}:{variant}"] = _overlay(cfg, overlay)
    for name, route in ROUTES.items():
        if "schedule" in route:
            cands = list(route["schedule"].get("_default") or [])
            base = {
                "candidates": cands,
                "input_modalities": _union_modalities(cands, "input_modalities", TEXT_ONLY),
                "output_modalities": _union_modalities(cands, "output_modalities", ("text",)),
            }
            out[name] = base
            if route.get("variants"):
                for variant, overlay in VARIANTS.items():
                    out[f"{name}:{variant}"] = {**base, **overlay}
        else:
            cands = view_names(route)
            out[name] = {
                "candidates": cands,
                "input_modalities": _union_modalities(cands, "input_modalities", TEXT_ONLY),
                "output_modalities": _union_modalities(cands, "output_modalities", ("text",)),
            }
    # 别名兼容：让旧名字在 MODEL_CONFIGS 里仍可查到目标配置（含变体条目）。
    for alias in ALIASES:
        target = resolve_alias(alias)
        if target in out:
            out[alias] = dict(out[target])
            for variant in VARIANTS:
                key = f"{target}:{variant}"
                if key in out:
                    out[f"{alias}:{variant}"] = dict(out[key])
    return out


def validate() -> None:
    """启动校验：名字唯一、引用存在、路由只含同族端点、投影只指向普通路由。"""
    for name, ep in ENDPOINTS.items():
        if "channel" not in ep and not ("base_url" in ep and "api_key" in ep):
            raise ValueError(f"端点 {name} 未声明 channel 或内联 base_url/api_key")
    for name, route in ROUTES.items():
        if name in ENDPOINTS:
            raise ValueError(f"{name} 同时是端点与路由")
        if "derived_from" in route:
            parent_name = route["derived_from"]
            parent = ROUTES.get(parent_name)
            if not parent or "schedule" not in parent:
                raise ValueError(f"投影 {name} 的父路由无效: {parent_name}")
            if "schedule" in route or "reasoning" in route or "max_tokens" in route:
                raise ValueError(f"投影 {name} 不能声明 schedule/reasoning/max_tokens")
            if not view_names(route):
                raise ValueError(f"投影 {name} 在 _default 槽位结果为空")
            continue
        families = {ENDPOINTS[n].get("family") for n in route.get("schedule", {}).get("_default", [])}
        if None in families or len(families) != 1:
            raise ValueError(f"路由 {name} 的端点缺失或跨族: {sorted(map(str, families))}")
        for slot, names in route["schedule"].items():
            for n in names:
                if n not in ENDPOINTS:
                    raise ValueError(f"路由 {name} 引用了未知端点: {n}")
                if ENDPOINTS[n].get("family") not in families:
                    raise ValueError(f"路由 {name} 槽位 {slot} 混入其它模型族: {n}")
    for alias, target in ALIASES.items():
        if alias in ENDPOINTS or alias in ROUTES:
            raise ValueError(f"别名 {alias} 与实体重名")
        if resolve_alias(alias) == alias and target not in ENDPOINTS and target not in ROUTES:
            raise ValueError(f"别名 {alias} 指向未知目标: {target}")
    # 循环别名
    for alias in ALIASES:
        seen, cur = set(), alias
        while cur in ALIASES:
            if cur in seen:
                raise ValueError(f"别名循环: {alias}")
            seen.add(cur)
            cur = ALIASES[cur]


validate()
