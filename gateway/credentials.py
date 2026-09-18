"""凭证提供器（PROP-083 P6）：静态 / OAuth 刷新的统一抽象。

协议/传输层只问「给我认证头」，不关心来源（静态 api_key / OAuth 自动刷新 / vault）。
- StaticKeyProvider：现状（config 的 api_key 静态注入），为当前唯一来源
- OAuthRefreshProvider：OAuth 自动刷新（PROP-081 codex_auth：过期→refresh→写回，文件锁），
  供 Codex 订阅上游（PROP-084 Step A）等 OAuth 上游复用；auth_headers() 返回认证相关头。
  按内容自动识别两种凭证文件格式：官方 Codex 软件 `~/.codex/auth.json`（默认）与 Pi 旧格式。
- build_credential_provider：按通道配置选择凭证提供器（oauth_provider 字段分发）
"""

from __future__ import annotations

import base64
import fcntl
import json
import logging
import os
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Callable, Optional

logger = logging.getLogger(__name__)

OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"  # 官方 Codex CLI OAuth client id
DEFAULT_CREDENTIAL_PATH = "~/.codex/auth.json"
CODEX_ORIGINATOR = "codex_cli_rs"
PI_ORIGINATOR = "pi"
ACCOUNT_DIR = os.path.expanduser("~/.codex/accounts")
CURRENT_ACCOUNT_FILE = os.path.expanduser("~/.codex/current-account")

_token_cache: dict = {
    "expires": 0, "access": "", "account_id": "", "originator": "",
    "account": "", "mtime_ns": 0,
}


def current_account_name() -> str:
    try:
        name = Path(CURRENT_ACCOUNT_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not name or Path(name).name != name:
        return ""
    return name


def current_account_path() -> str:
    name = current_account_name()
    if not name:
        return ""
    return str(Path(ACCOUNT_DIR) / name / "auth.json")


def _credential_mtime(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _sync_current_account(path: str) -> None:
    source = current_account_path()
    if not source or os.path.abspath(source) == os.path.abspath(path):
        return
    source_path = Path(source)
    source_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        if source_path.read_bytes() == Path(path).read_bytes():
            return
    except OSError:
        pass
    tmp = source_path.with_name(f".{source_path.name}.tmp.{os.getpid()}")
    shutil.copyfile(path, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, source_path)


def reconcile_current_account() -> None:
    if not current_account_path() or not os.path.isfile(DEFAULT_CREDENTIAL_PATH):
        return
    with open(f"{DEFAULT_CREDENTIAL_PATH}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            _sync_current_account(DEFAULT_CREDENTIAL_PATH)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def invalidate_token_cache() -> None:

    _token_cache.update(expires=0, access="", account_id="", originator="", account="", mtime_ns=0)


def _account_name_valid(name: str) -> bool:
    return bool(name) and Path(name).name == name and name not in {".", ".."}


def account_auth_path(name: str) -> str:
    if not _account_name_valid(name):
        raise ValueError("账户名只能是单层目录名")
    return str(Path(ACCOUNT_DIR) / name / "auth.json")


def list_account_names() -> list[str]:
    root = Path(ACCOUNT_DIR)
    try:
        return sorted(
            p.name for p in root.iterdir()
            if p.is_dir() and _account_name_valid(p.name) and (p / "auth.json").is_file()
        )
    except OSError:
        return []


def _atomic_copy(source: str, target: str) -> None:
    target_path = Path(target)
    target_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    shutil.copyfile(source, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, target_path)


def switch_account(name: str) -> None:
    source = account_auth_path(name)
    if not os.path.isfile(source):
        raise FileNotFoundError(f"账户不存在: {name}")
    with open(f"{DEFAULT_CREDENTIAL_PATH}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with open(source, encoding="utf-8") as f:
            data = json.load(f)
        if not _is_codex_auth(data):
            raise ValueError(f"账户 {name} 不是官方 Codex auth.json 格式")
        _atomic_copy(source, DEFAULT_CREDENTIAL_PATH)
        _set_current_account(name)
        invalidate_token_cache()
        fcntl.flock(lock, fcntl.LOCK_UN)


def _set_current_account(name: str) -> None:
    marker = Path(CURRENT_ACCOUNT_FILE)
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = marker.with_name(f".{marker.name}.tmp.{os.getpid()}")
    tmp.write_text(name + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, marker)


def _write_json_atomic(data: dict, target: str) -> None:
    target_path = Path(target)
    target_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, target_path)


def import_pi_account(name: str, source: str) -> None:
    with open(source, encoding="utf-8") as f:
        data = json.load(f)
    if _is_codex_auth(data):
        normalized = data
    else:
        cred = data.get("openai-codex") or {}
        if not cred.get("access") or not cred.get("refresh") or not cred.get("accountId"):
            raise ValueError("Pi auth.json 中缺少 openai-codex 凭证")
        normalized = {
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": None,
            "tokens": {
                "access_token": cred["access"],
                "refresh_token": cred["refresh"],
                "account_id": cred["accountId"],
            },
            "last_refresh": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
    target = account_auth_path(name)
    with open(f"{DEFAULT_CREDENTIAL_PATH}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write_json_atomic(normalized, target)
        _atomic_copy(target, DEFAULT_CREDENTIAL_PATH)
        _set_current_account(name)
        invalidate_token_cache()
        fcntl.flock(lock, fcntl.LOCK_UN)


def import_current_account(name: str) -> None:
    import_pi_account(name, DEFAULT_CREDENTIAL_PATH)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _is_codex_auth(data: object) -> bool:
    """官方 Codex auth.json：顶层含 tokens 对象（access_token/refresh_token/account_id）。"""
    return isinstance(data, dict) and isinstance(data.get("tokens"), dict)


def _jwt_exp_ms(token: str) -> int:
    """从 JWT access_token 的 payload 解出 exp（毫秒）；非 JWT 或解析失败返回 0。"""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return int(claims["exp"]) * 1000
    except Exception:  # noqa: BLE001  # 非 JWT / 字段缺失 → 交由刷新逻辑兜底
        return 0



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

    按内容自动识别两种凭证文件格式（默认官方 Codex 软件路径 ~/.codex/auth.json）：
    - 官方 Codex 软件 auth.json（{auth_mode, tokens:{access_token, refresh_token, account_id,
      id_token}, last_refresh}）：无 expires 字段，由 access_token 的 JWT `exp` 推断；刷新时
      refresh token 轮换、id_token 一并写回，并更新 last_refresh。
    - Pi 旧格式 auth.json（{account: {type: oauth, access, refresh, expires, accountId}}）：
      expires 为绝对毫秒时间戳，Date.now() >= expires 判定过期。

    通用约定：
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
        self._is_codex: Optional[bool] = None  # 格式缓存（首次读取时确定）

    # ---- 凭证读写 ----
    def _raw(self) -> dict:
        with open(self._credential_path) as f:
            return json.load(f)

    def _codex_format(self) -> bool:
        """凭证文件是否为官方 Codex 格式（结果缓存，供 auth_headers 选择 originator）。"""
        if self._is_codex is None:
            try:
                self._is_codex = _is_codex_auth(self._raw())
            except Exception:  # noqa: BLE001  # 读失败时按 Pi 处理，交由调用方报错
                self._is_codex = False
        return self._is_codex

    def _originator(self) -> str:
        """认证身份头 originator：官方 Codex 凭证 → codex_cli_rs，Pi 凭证 → pi。"""
        return CODEX_ORIGINATOR if self._codex_format() else PI_ORIGINATOR

    def _read_cred(self) -> dict:
        """读取并归一化为 {access, refresh, expires, account_id}（屏蔽两种文件格式差异）。"""
        data = self._raw()
        if _is_codex_auth(data):
            self._is_codex = True
            tokens = data.get("tokens") or {}
            access = tokens.get("access_token") or ""
            if not access:
                raise RuntimeError(f"凭证文件 {self._credential_path} 缺少 tokens.access_token")
            # 官方格式无 expires 字段：从 JWT exp 推断（缺失则 0，由刷新逻辑兜底）
            expires = _jwt_exp_ms(access) or 0
            return {"access": access, "refresh": tokens.get("refresh_token") or "",
                    "expires": expires, "account_id": tokens.get("account_id") or ""}
        self._is_codex = False
        cred = data.get(self._account)
        if not cred or not isinstance(cred, dict):
            raise RuntimeError(f"凭证文件 {self._credential_path} 中无 {self._account} OAuth 条目")
        return {"access": cred.get("access") or "", "refresh": cred.get("refresh") or "",
                "expires": cred.get("expires", 0) or 0, "account_id": cred.get("accountId") or ""}

    def _write_back(self, access: str, refresh: str, expires: int, id_token: Optional[str] = None) -> None:
        """把刷新结果写回原文件，保持原格式（Codex 官方 / Pi）。"""
        data = self._raw()
        if _is_codex_auth(data):
            tokens = dict(data.get("tokens") or {})
            tokens["access_token"] = access
            tokens["refresh_token"] = refresh
            if id_token:
                tokens["id_token"] = id_token
            data["tokens"] = tokens
            data["last_refresh"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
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
        _sync_current_account(self._credential_path)

    @staticmethod
    def _unpack_refresh(result: tuple) -> tuple:
        """兼容 3 元组 (access, refresh, expires) 与 4 元组 (+ id_token) 的刷新实现。"""
        if len(result) >= 4:
            return result[0], result[1], result[2], result[3]
        return result[0], result[1], result[2], None

    # ---- 刷新 ----
    def _default_refresh(self, refresh: str) -> tuple:
        """默认刷新实现：POST auth.openai.com/oauth/token。返回 (access, refresh, expires_ms, id_token)。"""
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
        new_expires = _now_ms() + int(j["expires_in"]) * 1000
        return j["access_token"], j["refresh_token"], new_expires, j.get("id_token")

    def _refresh_with_lock(self) -> str:
        """文件锁内「重读→判过期→刷新→写回」。返回新 access。"""
        lock_path = f"{self._credential_path}.lock"
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                # 锁内重读：可能其它实例已刷新成功
                cred = self._read_cred()
                if _now_ms() < cred.get("expires", 0):
                    return cred.get("access") or ""
                refresh = cred.get("refresh") or ""
                if not refresh:
                    raise RuntimeError("OAuth 凭证无 refresh token，无法自动刷新")
                access, new_refresh, expires, id_token = self._unpack_refresh(self._refresh_impl(refresh))
                self._write_back(access, new_refresh, expires, id_token)
                logger.info("OAuth access token 已刷新（%s），新 expires=%s", self._account, expires)
                return access
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def get_access_token(self) -> str:
        """获取有效 access token：进程缓存未过期直接用；否则读凭证判过期，过期则刷新（文件锁）并写回。"""
        now_ms = _now_ms()
        if self._credential_path == DEFAULT_CREDENTIAL_PATH:
            reconcile_current_account()
        cache_account = current_account_name() if self._credential_path == DEFAULT_CREDENTIAL_PATH else ""
        cache_mtime = _credential_mtime(self._credential_path)
        cache_matches = self._credential_path != DEFAULT_CREDENTIAL_PATH or (
            _token_cache.get("account") == cache_account
            and _token_cache.get("mtime_ns") == cache_mtime
        )
        if (_token_cache.get("expires", 0) > now_ms
                and _token_cache.get("access")
                and cache_matches):
            return _token_cache["access"]
        cred = self._read_cred()
        if now_ms < cred.get("expires", 0):
            access = cred.get("access") or ""
            if not access:
                raise RuntimeError(f"OAuth 凭证 {self._account} 缺少 access")
            _token_cache.update(expires=cred["expires"], access=access,
                                account_id=cred.get("account_id") or "",
                                originator=self._originator(), account=cache_account,
                                mtime_ns=_credential_mtime(self._credential_path))
            return access
        access = self._refresh_with_lock()
        cred = self._read_cred()
        _token_cache.update(expires=cred.get("expires", 0), access=access,
                            account_id=cred.get("account_id") or "",
                            originator=self._originator(), account=cache_account,
                            mtime_ns=_credential_mtime(self._credential_path))
        return access

    def force_refresh(self) -> str:
        """无视进程缓存与本地 expires，强制刷新并覆盖缓存与文件。

        用于服务端 401 token_expired（如套餐变更吊销旧 access）：本地 expires 可能仍未到，
        但服务端已不认，此时唯一出路是强制 refresh（refresh token 会轮换，须写回并更新缓存）。

        并发安全：锁内若发现文件 access 已被其它实例/外部（如 Pi CLI）刷新（与进程缓存不一致），
        直接采用文件新 token，不重复 refresh（避免 refresh token 轮换竞态 → invalid_grant）。
        """
        lock_path = f"{self._credential_path}.lock"
        cache_account = current_account_name() if self._credential_path == DEFAULT_CREDENTIAL_PATH else ""
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                cred = self._read_cred()
                cached = _token_cache.get("access") or ""
                if cred.get("access") and cred["access"] != cached:
                    # 外部已把文件 access 刷新（进程缓存旧，如官方 Codex CLI 登录/续期）→ 直接采用，无需再刷
                    _token_cache.update(expires=cred.get("expires", 0), access=cred["access"],
                                        account_id=cred.get("account_id") or "",
                                        originator=self._originator(), account=cache_account,
                                        mtime_ns=_credential_mtime(self._credential_path))
                    _sync_current_account(self._credential_path)
                    logger.info("OAuth 凭证文件已被外部刷新（%s），直接采用新 access", self._account)
                    return cred["access"]
                refresh = cred.get("refresh") or ""
                if not refresh:
                    raise RuntimeError("OAuth 凭证无 refresh token，无法强制刷新")
                access, new_refresh, expires, id_token = self._unpack_refresh(self._refresh_impl(refresh))
                self._write_back(access, new_refresh, expires, id_token)
                _token_cache.update(expires=expires, access=access,
                                    account_id=cred.get("account_id") or "",
                                    originator=self._originator(), account=cache_account,
                                    mtime_ns=_credential_mtime(self._credential_path))
                logger.info("OAuth access token 已强制刷新（%s，服务端 401 恢复），新 expires=%s",
                            self._account, expires)
                return access
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def auth_headers(self, config: dict) -> dict:
        """返回认证相关头：Authorization + chatgpt-account-id + originator。

        originator 随凭证来源对齐：官方 Codex 软件凭证 → codex_cli_rs；Pi 旧凭证 → pi。
        """
        access = self.get_access_token()
        account_id = _token_cache.get("account_id") or ""
        if not account_id:
            account_id = self._read_cred().get("account_id") or ""
        originator = _token_cache.get("originator") or self._originator()
        return {
            "Authorization": f"Bearer {access}",
            "chatgpt-account-id": account_id,
            "originator": originator,
        }


def build_credential_provider(config: dict) -> CredentialProvider:
    """按通道配置选择凭证提供器。oauth_provider 字段 → OAuthRefreshProvider（account=字段值）。"""
    oauth = config.get("oauth_provider")
    if oauth:
        return OAuthRefreshProvider(config.get("credential_path"), account=oauth)
    return StaticKeyProvider()
