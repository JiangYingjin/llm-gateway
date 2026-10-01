"""从指定的 Codex auth.json 读取当前凭证。刷新由 CXA 管理。"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class CredentialProvider(ABC):
    @abstractmethod
    def auth_headers(self, config: dict) -> dict:
        """返回上游请求所需的认证头。"""


class StaticKeyProvider(CredentialProvider):
    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key

    def auth_headers(self, config: dict) -> dict:
        key = self._api_key or config.get("api_key") or ""
        return {"Authorization": f"Bearer {key}"}


class CodexCredentialProvider(CredentialProvider):
    """每次请求直接读取 Codex auth.json，不缓存、不刷新、不写回。"""

    def __init__(self, credential_path: Optional[str] = None):
        self._credential_path = Path(credential_path or "~/.codex/auth.json").expanduser()

    def auth_headers(self, config: dict) -> dict:
        try:
            data = json.loads(self._credential_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"无法读取 Codex 凭证文件 {self._credential_path}: {exc}") from exc

        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, dict) or not tokens.get("access_token"):
            raise RuntimeError(f"Codex 凭证文件 {self._credential_path} 缺少 tokens.access_token")

        return {
            "Authorization": f"Bearer {tokens['access_token']}",
            "chatgpt-account-id": tokens.get("account_id") or "",
            "originator": "codex_cli_rs",
        }


def build_credential_provider(config: dict) -> CredentialProvider:
    """根据通道配置选择静态 API Key 或指定 Codex 凭证文件。"""
    if config.get("oauth_provider"):
        return CodexCredentialProvider(config.get("credential_path"))
    return StaticKeyProvider()
