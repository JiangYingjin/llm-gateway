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
    ARK_CODING_BASE_URL, ARK_AGENT_BASE_URL, OPENCODE_BASE_URL,
    CLASH_PROXY_URL, GEMINI_API_KEY,
)
from ..secrets import (
    ZDHT_API_KEY, ARK_JIANGYJ_API_KEY, ARK_FEISHU_API_KEY, ARK_DOUBAO_API_KEY,
    DEEPSEEK_API_KEY, OPENCODE_API_KEY, RAWCHAT_BASE_URL, RAWCHAT_API_KEY,
)


@dataclass
class Channel:
    base_url: str
    api_key: str
    proxy: Optional[str] = None        # ""=直连；None=默认走 CLASH_PROXY_URL
    headers: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    is_openrouter: bool = False


# 命名通道注册表（PROP-070）：多叶子共享同通道状态/配置时引用。
# 多数场景（1:1）直接用内联 dict，不必进注册表，避免空抽象。
CHANNELS: dict[str, Channel] = {
    "openrouter": Channel(
        base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY,
        headers={"HTTP-Referer": OPENROUTER_REFERER, "X-OpenRouter-Title": OPENROUTER_TITLE},
        is_openrouter=True,
    ),
    "deepseek": Channel(
        base_url="https://api.deepseek.com", api_key=DEEPSEEK_API_KEY,
        proxy="",  # 国内官方可直连（实测），不走 CLASH 绕远
    ),
    "rawchat": Channel(
        base_url=RAWCHAT_BASE_URL, api_key=RAWCHAT_API_KEY,
    ),
    "gemini": Channel(
        base_url="", api_key=GEMINI_API_KEY,
    ),
    "opencode": Channel(
        base_url=OPENCODE_BASE_URL, api_key=OPENCODE_API_KEY, proxy="",
    ),
    "ark-jiangyj": Channel(base_url=ARK_CODING_BASE_URL, api_key=ARK_JIANGYJ_API_KEY, proxy=""),
    "ark-feishu": Channel(base_url=ARK_CODING_BASE_URL, api_key=ARK_FEISHU_API_KEY, proxy=""),
    "ark-doubao": Channel(base_url=ARK_AGENT_BASE_URL, api_key=ARK_DOUBAO_API_KEY, proxy=""),
    "ark-zdht": Channel(base_url=ARK_CODING_BASE_URL, api_key=ZDHT_API_KEY, proxy=""),
}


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
    if ch.is_openrouter:
        out["_channel_is_openrouter"] = True
    if ch.extra:
        out.setdefault("extra_body", {}).update(ch.extra)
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
