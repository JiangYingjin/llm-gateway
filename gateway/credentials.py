"""凭证提供器（PROP-083 P6）：静态 / OAuth 刷新的统一抽象。

协议/传输层只问「给我认证头」，不关心来源（静态 api_key / OAuth 自动刷新 / vault）。
- StaticKeyProvider：现状（config 的 api_key 静态注入），为当前唯一来源
- OAuthRefreshProvider：Pi 式 OAuth（PROP-081 codex_auth：过期→refresh→写回，文件锁），
  供 Codex 订阅上游（PROP-084 Step A）等 OAuth 上游复用；auth_headers() 返回认证相关头。
- build_credential_provider：按通道配置选择凭证提供器（oauth_provider 字段分发）
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable, Optional

logger = logging.getLogger(__name__)

OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"  # 官方 Codex CLI OAuth client id
DEFAULT_CREDENTIAL_PATH = "~/.pi/agent/auth.json"

# 进程级 token 缓存（高频请求零文件 IO）：expires/access/account_id
_token_cache: dict = {"expires": 0, "access": "", "account_id": ""}


class CredentialProvider(ABC):
    """向请求提供认证信息。"""

    @abstractmethod
    def auth_headers(self, config: dict) -> dict:
        """返回需注入请求头的认证信息（如 Authorization: Bearer xxx）。"""

    def force_refresh(self) -> str:
        """强制刷新凭证（无视进程缓存与本地 expires）。静态凭证无刷新能力 → 返回空串。"""
        return ""


class StaticKeyProvider(CredentialProvider):
    """静态 api_key（现状）：从 config 读取，协议层当前即此来源。"""

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key

    def auth_headers(self, config: dict) -> dict:
        key = self._api_key or config.get("api_key") or ""
        return {"Authorization": f"Bearer {key}"}


class OAuthRefreshProvider(CredentialProvider):
    """OAuth 自动刷新（PROP-081/084）：access 过期 → refresh → 写回凭证文件（文件锁防并发刷新竞态）。

    凭证文件为 Pi 风格 auth.json（{account: {type: oauth, access, refresh, expires, accountId}}）：
    - expires 为绝对毫秒时间戳，Date.now() >= expires 判定过期
    - 刷新 POST auth.openai.com/oauth/token（grant_type=refresh_token），refresh 也会轮换，须一并写回
    - 文件锁（fcntl）包住「读→判过期→刷新→写回」整段，防多实例并发刷新导致 invalid_grant
    - 进程级缓存：未过期的高频调用零文件 IO；刷新后回填缓存
    """

    def __init__(
        self,
        credential_path: Optional[str] = None,
        account: str = "openai-codex",
        refresh_impl: Optional[Callable[[str], tuple]] = None,
    ):
        self._credential_path = credential_path or DEFAULT_CREDENTIAL_PATH
        self._account = account
        self._refresh_impl = refresh_impl or self._default_refresh

    # ---- 凭证读写 ----
    def _read_cred(self) -> dict:
        with open(self._credential_path) as f:
            data = json.load(f)
        cred = data.get(self._account)
        if not cred or not isinstance(cred, dict):
            raise RuntimeError(f"凭证文件 {self._credential_path} 中无 {self._account} OAuth 条目")
        return cred

    def _write_back(self, access: str, refresh: str, expires: int) -> None:
        with open(self._credential_path) as f:
            data = json.load(f)
        cred = dict(data.get(self._account) or {})
        cred["type"] = "oauth"
        cred["access"] = access
        cred["refresh"] = refresh
        cred["expires"] = expires
        data[self._account] = cred
        tmp = f"{self._credential_path}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._credential_path)

    # ---- 刷新 ----
    def _default_refresh(self, refresh: str) -> tuple:
        """默认刷新实现：POST auth.openai.com/oauth/token。返回 (access, refresh, expires_ms)。"""
        body = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": refresh,
            "client_id": OAUTH_CLIENT_ID,
        }).encode()
        req = urllib.request.Request(OAUTH_TOKEN_URL, data=body, method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urllib.request.urlopen(req, timeout=30) as resp:
            j = json.loads(resp.read().decode())
        if not j.get("access_token") or not j.get("refresh_token"):
            raise RuntimeError(f"OAuth refresh 响应缺字段: {sorted(j)}")
        new_expires = int(time.time() * 1000) + int(j["expires_in"]) * 1000
        return j["access_token"], j["refresh_token"], new_expires

    def _refresh_with_lock(self) -> str:
        """文件锁内「重读→判过期→刷新→写回」。返回新 access。"""
        lock_path = f"{self._credential_path}.lock"
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                # 锁内重读：可能其它实例已刷新成功
                cred = self._read_cred()
                if time.time() * 1000 < cred.get("expires", 0):
                    return cred.get("access") or ""
                refresh = cred.get("refresh") or ""
                if not refresh:
                    raise RuntimeError("OAuth 凭证无 refresh token，无法自动刷新")
                access, new_refresh, expires = self._refresh_impl(refresh)
                self._write_back(access, new_refresh, expires)
                logger.info("OAuth access token 已刷新（%s），新 expires=%s", self._account, expires)
                return access
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def get_access_token(self) -> str:
        """获取有效 access token：进程缓存未过期直接用；否则读凭证判过期，过期则刷新（文件锁）并写回。"""
        now_ms = int(time.time() * 1000)
        if _token_cache.get("expires", 0) > now_ms:
            return _token_cache["access"]
        cred = self._read_cred()
        if now_ms < cred.get("expires", 0):
            access = cred.get("access") or ""
            if not access:
                raise RuntimeError(f"OAuth 凭证 {self._account} 缺少 access")
            _token_cache.update(expires=cred["expires"], access=access, account_id=cred.get("accountId") or "")
            return access
        access = self._refresh_with_lock()
        cred = self._read_cred()
        _token_cache.update(expires=cred.get("expires", 0), access=access,
                            account_id=cred.get("accountId") or "")
        return access

    def force_refresh(self) -> str:
        """无视进程缓存与本地 expires，强制刷新并覆盖缓存与文件。

        用于服务端 401 token_expired（如套餐变更吊销旧 access）：本地 expires 可能仍未到，
        但服务端已不认，此时唯一出路是强制 refresh（refresh token 会轮换，须写回并更新缓存）。

        并发安全：锁内若发现文件 access 已被其它实例/外部（如 Pi CLI）刷新（与进程缓存不一致），
        直接采用文件新 token，不重复 refresh（避免 refresh token 轮换竞态 → invalid_grant）。
        """
        lock_path = f"{self._credential_path}.lock"
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                cred = self._read_cred()
                cached = _token_cache.get("access") or ""
                if cred.get("access") and cred["access"] != cached:
                    # 外部已把文件 access 刷新（进程缓存旧）→ 直接采用，无需再刷
                    _token_cache.update(expires=cred.get("expires", 0), access=cred["access"],
                                        account_id=cred.get("accountId") or "")
                    logger.info("OAuth 凭证文件已被外部刷新（%s），直接采用新 access", self._account)
                    return cred["access"]
                refresh = cred.get("refresh") or ""
                if not refresh:
                    raise RuntimeError("OAuth 凭证无 refresh token，无法强制刷新")
                access, new_refresh, expires = self._refresh_impl(refresh)
                self._write_back(access, new_refresh, expires)
                _token_cache.update(expires=expires, access=access,
                                    account_id=cred.get("accountId") or "")
                logger.info("OAuth access token 已强制刷新（%s，服务端 401 恢复），新 expires=%s",
                            self._account, expires)
                return access
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def auth_headers(self, config: dict) -> dict:
        """返回认证相关头：Authorization + chatgpt-account-id + originator（复刻 Pi）。"""
        access = self.get_access_token()
        account_id = _token_cache.get("account_id") or ""
        if not account_id:
            cred = self._read_cred()
            account_id = cred.get("accountId") or ""
        return {
            "Authorization": f"Bearer {access}",
            "chatgpt-account-id": account_id,
            "originator": "pi",
        }


def build_credential_provider(config: dict) -> CredentialProvider:
    """按通道配置选择凭证提供器。oauth_provider 字段 → OAuthRefreshProvider（account=字段值）。"""
    oauth = config.get("oauth_provider")
    if oauth:
        return OAuthRefreshProvider(config.get("credential_path"), account=oauth)
    return StaticKeyProvider()
