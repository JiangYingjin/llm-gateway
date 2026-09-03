"""凭证提供器（PROP-083 P6）：静态 / OAuth 刷新 的统一抽象。

协议/传输层只问「给我认证头」，不关心来源（静态 api_key / OAuth 自动刷新 / vault）。
- StaticKeyProvider：现状（config 的 api_key 静态注入），为当前唯一来源
- OAuthRefreshProvider：Pi 式 OAuth（PROP-081 codex_auth：过期→refresh→写回，文件锁），
  为 Codex 订阅上游接入预留；接口已定义，接入时实现
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class CredentialProvider(ABC):
    """向请求提供认证信息。"""

    @abstractmethod
    def auth_headers(self, config: dict) -> dict:
        """返回需注入请求头的认证信息（如 Authorization: Bearer xxx）。"""


class StaticKeyProvider(CredentialProvider):
    """静态 api_key（现状）：从 config 读取，协议层当前即此来源。"""

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key

    def auth_headers(self, config: dict) -> dict:
        key = self._api_key or config.get("api_key") or ""
        return {"Authorization": f"Bearer {key}"}


class OAuthRefreshProvider(CredentialProvider):
    """OAuth 自动刷新（PROP-081 codex_auth 预留）：access 过期 → refresh → 写回凭证文件。

    Codex 订阅上游接入时实现（复用 ~/.pi/agent/auth.json + 文件锁防并发刷新竞态），
    见 docs/llm-gateway/PROP-081-codex-oauth-upstream.md。
    """

    def __init__(self, credential_path: Optional[str] = None):
        self._credential_path = credential_path

    def auth_headers(self, config: dict) -> dict:
        # TODO(PROP-081)：接入 Codex 时实现 get_access_token（过期→refresh→写回）+ chatgpt-account-id
        raise NotImplementedError("OAuthRefreshProvider 待 Codex 接入时实现（PROP-081）")


def build_credential_provider(config: dict) -> CredentialProvider:
    """按通道配置选择凭证提供器。当前仅静态；Codex 接入时按 oauth_provider 字段分发。"""
    if config.get("oauth_provider"):
        return OAuthRefreshProvider(config.get("credential_path"))
    return StaticKeyProvider()
