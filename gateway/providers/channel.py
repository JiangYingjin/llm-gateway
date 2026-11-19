"""通道层（PROP-070）：网络目标 + 鉴权 + 代理 的一等抽象。

「一切皆模型」下，通道是叶子的隐形私有属性。本模块提供：
- Channel：base_url / api_key / proxy / 归属头 的载体
- CHANNELS：命名通道注册表（多叶子共享时引用）
- resolve_channel(cfg)：把叶子配置里的 channel（dict 或注册表名）解析成具体字段，
  并合并回 cfg（base_url/api_key/proxy/extra），供 protocol 使用。

兼容：旧配置用 provider + base_url/api_key（视为「协议 + 内联通道」），
本模块在显式 channel 缺失时回退旧字段，保证零破坏。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..settings import (
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_REFERER, OPENROUTER_TITLE,
    CLASH_PROXY_URL, GEMINI_API_KEY,  # KIMI_CODING_BASE_URL 随 kimi 通道停用（2026-11-19）
)
from ..secrets import (
    # KIMI_CODING_PLAN_API_KEY,  # 随 kimi 通道停用（2026-11-19）
    # RAWCHAT_BASE_URL, RAWCHAT_API_KEY,  # 随 rawchat 通道停用（2026-11-19）
    # AICODEMIRROR_BASE_URL, AICODEMIRROR_API_KEY,  # 随 aicodemirror 通道停用（2026-11-19）
    DEEPSEEK_API_KEY, CPA_API_KEY,
)


@dataclass
class Channel:
    base_url: str
    api_key: str
    provider: str = "openai-chat-completions"   # 默认协议：openai-chat-completions / openai-responses / gemini
    protocols: Optional[list] = None    # Phase 4：多协议端点声明（如 ["openai-chat-completions", "openai-responses"]）
    proxy: Optional[str] = None        # ""=直连；None=默认走 CLASH_PROXY_URL
    headers: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    # PROP-082/084 Codex WS：传输 / 上游路径 / OAuth 凭证提供器（credentials.py）
    transport: str = "sse"             # sse / websocket / auto（WS 增量续聊时启用）
    ttft_timeout: Optional[float] = None  # 首个上游输出事件超时（秒）；None 使用协议默认值
    path: Optional[str] = None         # 覆盖上游路径（如 /codex/responses，默认协议端点）
    # Images API 端点：images_path 是站点前缀（如 /codex/images），实际请求 `<前缀>/generations|edits`；
    # 缺省走 /images（OpenAI 官方兼容）。images_timeout 覆盖单次图片调用的读超时。
    images_path: Optional[str] = None
    images_timeout: Optional[float] = None
    oauth_provider: Optional[str] = None  # 标记 Codex OAuth 通道，由凭证文件路径选择账号
    credential_path: Optional[str] = None # OAuth 凭证文件路径（默认官方 Codex 软件 ~/.codex/auth.json）
    use_zstd: bool = False             # 请求体 zstd 压缩（Codex 可选优化）
    # 路由决策元数据（PROP-060 策略路由，原 Upstream 承载）
    cost_level: float = 0.5             # 成本优先级（0~1，越高越优先）
    time_windows: dict = field(default_factory=dict)   # 时段偏好 {"HH:MM-HH:MM": factor, "_default": f}
    quota_threshold: float = 0.0        # 配额余量阈值：低于该比例降权（0=不启用）
    reasoning: Optional[dict] = None    # 通道默认思考行为（模型未显式配置时继承）
    max_tokens: Optional[int] = None


# 命名通道注册表（PROP-070）：多叶子共享同通道状态/配置时引用。
# 同时承载路由决策元数据（PROP-060，原 UPSTREAMS 职责）——通道是物理属性，成本/时段/配额属通道。
CHANNELS: dict[str, Channel] = {
    "openrouter": Channel(
        base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY,
        headers={"HTTP-Referer": OPENROUTER_REFERER, "X-OpenRouter-Title": OPENROUTER_TITLE},
        protocols=["openai-chat-completions", "openai-responses"],
        max_tokens=384000,
        cost_level=0.42,  # ¥14.45，学校储值已付（边际低）但额度有限，仅略优于官方
    ),
    "deepseek": Channel(
        base_url="https://api.deepseek.com", api_key=DEEPSEEK_API_KEY,
        provider="openai-responses", proxy="", max_tokens=384000,
        # 冷启动 200k+ 上下文的 prefill 可超过 20s（默认首事件超时）；实测一次
        # 150k 冷请求触发 20s 超时重连，TTFT 被放大到 30s 并给通道写冷却。
        # 45s 覆盖历史最大 14.5s 与冷启动长尾，避免同一大请求被重复提交。
        ttft_timeout=45.0,
        cost_level=0.25,  # ¥14.45 原价实时扣费；最终兜底，排在订阅/中转之后
    ),
    # 2026-11-19 全量停用 rawchat / aicodemirror：两个通道一并注释。
    # 恢复时需同时恢复 secrets.py 的 RAWCHAT_* / AICODEMIRROR_* 凭据、terra/sol 叶子、前缀规则与别名。
    # "rawchat": Channel(
    #     base_url=RAWCHAT_BASE_URL, api_key=RAWCHAT_API_KEY,
    #     provider="openai-responses",
    # ),
    # "aicodemirror": Channel(
    #     base_url=AICODEMIRROR_BASE_URL, api_key=AICODEMIRROR_API_KEY,
    #     provider="openai-responses",
    # ),
    "gemini": Channel(
        base_url="", api_key=GEMINI_API_KEY, provider="gemini",
    ),
    # 2026-11-19 全量停用 oc / ark：通道、叶子、别名、路由规则一并注释。
    # 恢复时需同时恢复 settings.py 的 OPENCODE_*/ARK_* URL 常量与 secrets 凭据。
    # "opencode": Channel(
    #     base_url=OPENCODE_BASE_URL, api_key=OPENCODE_API_KEY, proxy="", max_tokens=384000,
    #     provider="openai-responses", cost_level=0.85,
    # ),
    # 2026-11-19 全量停用 ark：三个账号通道一并注释。
    # "ark-jiangyj": Channel(
    #     base_url=ARK_CODING_BASE_URL, api_key=ARK_JIANGYJ_API_KEY, proxy="", max_tokens=384000,
    #     cost_level=0.75,  # CodingPlan Lite（jiangyj，40元档）
    #     time_windows={"09:00-12:00": 1.0, "14:00-18:00": 1.0, "_default": 0.6},
    # ),
    # "ark-feishu": Channel(
    #     base_url=ARK_CODING_BASE_URL, api_key=ARK_FEISHU_API_KEY, proxy="", max_tokens=384000,
    #     cost_level=0.75,  # Coding Plan Pro（feishu）
    #     time_windows={"09:00-12:00": 1.0, "14:00-18:00": 1.0, "_default": 0.6},
    # ),
    # "ark-doubao": Channel(
    #     base_url=ARK_AGENT_BASE_URL, api_key=ARK_DOUBAO_API_KEY, provider="openai-responses",
    #     proxy="", max_tokens=384000,
    #     cost_level=0.75,  # AgentPlan Medium（doubao）
    #     time_windows={"09:00-12:00": 1.0, "14:00-18:00": 1.0, "_default": 0.6},
    # ),
    # 2026-11-19 全量停用 kimi：通道一并注释。
    # 恢复时需同时恢复 settings.py 的 KIMI_CODING_BASE_URL 与 secrets 凭据，以及叶子/别名/路由规则。
    # "kimi": Channel(
    #     base_url=KIMI_CODING_BASE_URL, api_key=KIMI_CODING_PLAN_API_KEY,
    #     provider="openai-responses", proxy="", max_tokens=8192,
    #     cost_level=1.0,  # Coding Plan 为订阅制，模型配置使用零 token 成本记账
    # ),
    # Codex OAuth 凭证由 CXA 刷新；网关每次请求读取指定文件。
    # protocols 同时声明 Images API（Codex 客户端图像工具直连 /codex/images/*）。
    "codex-current": Channel(
        base_url="https://chatgpt.com/backend-api", api_key="",
        provider="openai-responses", protocols=["openai-responses", "openai-images"],
        proxy=CLASH_PROXY_URL, transport="auto",
        ttft_timeout=20.0, images_timeout=300.0, images_path="/codex/images",
        path="/codex/responses", oauth_provider="openai-codex", use_zstd=True,
        credential_path="~/.codex/auth.json",
    ),
    "codex-jyjcx": Channel(
        base_url="https://chatgpt.com/backend-api", api_key="",
        provider="openai-responses", protocols=["openai-responses", "openai-images"],
        proxy=CLASH_PROXY_URL, transport="auto",
        ttft_timeout=20.0, images_timeout=300.0, images_path="/codex/images",
        path="/codex/responses", oauth_provider="openai-codex", use_zstd=True,
        credential_path="~/.codex/accounts/i.jyj.cx.json",
    ),
    "codex-zdevin": Channel(
        base_url="https://chatgpt.com/backend-api", api_key="",
        provider="openai-responses", protocols=["openai-responses", "openai-images"],
        proxy=CLASH_PROXY_URL, transport="auto",
        ttft_timeout=20.0, images_timeout=300.0, images_path="/codex/images",
        path="/codex/responses", oauth_provider="openai-codex", use_zstd=True,
        credential_path="~/.codex/accounts/i.zdev.in.json",
    ),
    # 本地 CLIProxyAPI（CPA）数据面：让 /v1 直接消费 CPA 提供的各类订阅模型，
    # 包括 Codex、Antigravity 等（与内建 codex channel 的官方 OAuth 直连并列）。
    # CPA 只认 /v1/ 前缀，且自身管理 OAuth 与配额；网关按普通上游对接，proxy 走直连。
    # CPA 自身也提供 /v1/images/* 数据面（direct / responses hosted 两条路），预留 images 声明。
    "cpa": Channel(
        base_url="http://127.0.0.1:8034", api_key=CPA_API_KEY, proxy="",
        provider="openai-responses", protocols=["openai-responses", "openai-images"],
        path="/v1/responses", images_path="/v1/images", transport="sse",
        cost_level=1.0,
    ),
}

# 兼容既有模型配置，等同于当前 auth.json。
CHANNELS["codex"] = CHANNELS["codex-current"]


def _chan_to_cfg(ch: Channel) -> dict:
    """把 Channel 展开成 cfg 里 protocol 可读的通道字段。"""
    out = {
        "base_url": ch.base_url,
        "api_key": ch.api_key,
    }
    if ch.proxy is not None:
        out["proxy"] = ch.proxy
    if ch.headers:
        out["_channel_headers"] = ch.headers
    if ch.extra:
        out.setdefault("extra_body", {}).update(ch.extra)
    if ch.transport != "sse":
        out["transport"] = ch.transport
    if ch.ttft_timeout is not None:
        out["ttft_timeout"] = ch.ttft_timeout
    if ch.path:
        out["path"] = ch.path
    if ch.images_path:
        out["images_path"] = ch.images_path
    if ch.images_timeout is not None:
        out["images_timeout"] = ch.images_timeout
    if ch.oauth_provider:
        out["oauth_provider"] = ch.oauth_provider
    if ch.credential_path:
        out["credential_path"] = ch.credential_path
    if ch.use_zstd:
        out["use_zstd"] = True
    if ch.protocols:
        out["_channel_protocols"] = list(ch.protocols)
    return out


def resolve_channel(cfg: dict) -> dict:
    """把叶子配置里的 channel 解析成协议可用字段，合并进新 dict 返回。

    解析顺序（PROP-070 显式指定通道为一等能力）：
    1. cfg["channel"] 为 dict → 直接展开（内联通道，显式最高优先）
    2. cfg["channel"] 为 str → 查 CHANNELS 注册表
    3. 旧字段 base_url/api_key（legacy 内联通道）→ 保留原样
    4. 都无 → 空（protocol 内部可再兜底默认，作为安全网）

    不影响原 cfg（返回新 dict），幂等。
    """
    merged = dict(cfg)
    ch = cfg.get("channel")
    if isinstance(ch, dict):
        for k, v in ch.items():
            merged[k] = v
        return merged
    if isinstance(ch, str):
        chan = CHANNELS.get(ch)
        if chan:
            merged.update(_chan_to_cfg(chan))
            return merged
    # legacy：已有 base_url/api_key 则保持（很可能就是内联通道）
    return merged
