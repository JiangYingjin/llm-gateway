#!/usr/bin/env python3
"""OAuthRefreshProvider 单测（PROP-084 Step A）：未过期直用 / 过期刷新写回 / 进程缓存 / 刷新失败重读。

用注入 refresh_impl 规避真实网络；临时 auth.json 模拟凭证文件。
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, "/opt/llm-gateway")

import gateway.credentials as credentials  # noqa: E402
from gateway.credentials import OAuthRefreshProvider, import_pi_account, reconcile_current_account  # noqa: E402


def _write_cred(path, *, access="acc_old", refresh="rt_old", expires=None, account_id="acct_1"):
    cred = {"type": "oauth", "access": access, "refresh": refresh,
            "expires": expires if expires is not None else int(time.time() * 1000) + 3600_000,
            "accountId": account_id}
    with open(path, "w") as f:
        json.dump({"openai-codex": cred}, f)


def _reset_cache():
    credentials.invalidate_token_cache()


def _new_provider(path, refresh_impl):
    return OAuthRefreshProvider(path, account="openai-codex", refresh_impl=refresh_impl)


def test_headers_unexpired():
    """未过期：不刷新，直接返回认证头（含 accountId + originator）。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p)
        calls = []
        prov = _new_provider(p, lambda r: calls.append(r) or ("x", "x", 1))
        h = prov.auth_headers({})
        assert h["Authorization"] == "Bearer acc_old"
        assert h["chatgpt-account-id"] == "acct_1"
        assert h["originator"] == "pi"
        assert calls == [], "未过期不应触发刷新"
    _reset_cache()


def test_expired_refresh_and_write_back():
    """过期：刷新（注入实现），新三件套写回文件，返回新 access。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) - 1000)
        seen = {}

        def fake_refresh(refresh):
            seen["refresh"] = refresh
            return "acc_new", "rt_new", int(time.time() * 1000) + 1800_000

        prov = _new_provider(p, fake_refresh)
        assert prov.get_access_token() == "acc_new"
        assert seen["refresh"] == "rt_old"
        # 写回验证
        with open(p) as f:
            cred = json.load(f)["openai-codex"]
        assert cred["access"] == "acc_new"
        assert cred["refresh"] == "rt_new"
        assert cred["expires"] > time.time() * 1000
        assert cred["type"] == "oauth"
    _reset_cache()


def test_process_cache_avoids_file_read():
    """进程缓存：刷新后后续调用零文件 IO（删除文件仍可用缓存）。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) - 1000)
        prov = _new_provider(p, lambda r: ("acc_new", "rt_new", int(time.time() * 1000) + 3600_000))
        prov.get_access_token()
        os.remove(p)
        # 缓存命中，不读文件
        assert prov.auth_headers({})["Authorization"] == "Bearer acc_new"
    _reset_cache()


def test_concurrent_refresh_single_call():
    """并发语义：第二个实例锁内重读已刷新凭证 → 不重复刷新（返回已刷新 access）。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) - 1000)
        counter = {"n": 0}

        def fake_refresh(refresh):
            counter["n"] += 1
            # 模拟：第一次刷新后直接写回文件（第二个实例锁内重读将看到新凭证）
            _write_cred(p, access=f"acc_new_{counter['n']}", refresh="rt_new",
                        expires=int(time.time() * 1000) + 3600_000)
            return f"acc_new_{counter['n']}", "rt_new", int(time.time() * 1000) + 3600_000

        prov1 = _new_provider(p, fake_refresh)
        prov2 = _new_provider(p, fake_refresh)
        a1 = prov1.get_access_token()
        a2 = prov2.get_access_token()
        assert a1 == a2
        assert counter["n"] == 1, "两实例应只刷新一次（第二实例锁内重读复用）"
    _reset_cache()


def test_auth_headers_after_refresh():
    """过期刷新后 auth_headers 带新 access + accountId。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) - 1000, account_id="acct_x")
        prov = _new_provider(p, lambda r: ("acc_after", "rt_after", int(time.time() * 1000) + 3600_000))
        h = prov.auth_headers({})
        assert h["Authorization"] == "Bearer acc_after"
        assert h["chatgpt-account-id"] == "acct_x"
    _reset_cache()


def test_force_refresh_even_when_local_unexpired():
    """服务端 401 token_expired：本地未过期也强制刷新（无视进程缓存与文件 expires）。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) + 3600_000)  # 本地未过期
        calls = []
        prov = _new_provider(p, lambda r: calls.append(r) or ("acc_forced", "rt_forced", int(time.time() * 1000) + 3600_000))
        _reset_cache()
        prov.get_access_token()  # 先填充进程缓存（本地未过期 → 不刷新）
        assert calls == []
        assert prov.force_refresh() == "acc_forced"
        assert calls == ["rt_old"], "force_refresh 应无视本地未过期强制刷新"
        # 进程缓存已覆盖为新 token
        assert prov.auth_headers({})["Authorization"] == "Bearer acc_forced"
        with open(p) as f:
            cred = json.load(f)["openai-codex"]
        assert cred["access"] == "acc_forced" and cred["refresh"] == "rt_forced"
    _reset_cache()


def test_force_refresh_reuse_externally_refreshed():
    """并发/外部已刷新（文件 access ≠ 进程缓存）→ 直接采用文件新 token，不重复刷新。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_cred(p, expires=int(time.time() * 1000) - 1000)
        calls = []
        prov = _new_provider(p, lambda r: calls.append(r) or ("acc_new", "rt_new", int(time.time() * 1000) + 3600_000))
        _reset_cache()
        # 外部（如 Pi CLI）已把文件刷新成 acc_external；进程缓存为空/旧（≠ 文件）
        _write_cred(p, access="acc_external", refresh="rt_external", expires=int(time.time() * 1000) + 3600_000)
        assert prov.force_refresh() == "acc_external"
        assert calls == [], "文件已被外部刷新 → 不应再调 refresh_impl"
        assert prov.auth_headers({})["Authorization"] == "Bearer acc_external"
    _reset_cache()


def _jwt(exp_ms):
    """构造仅含 exp 的假 JWT（供官方 Codex 格式的 expires 推断）。"""
    import base64
    payload = base64.urlsafe_b64encode(
        json.dumps({"exp": exp_ms // 1000}).encode()).rstrip(b"=").decode()
    return f"header.{payload}.sig"


def _write_codex_cred(path, *, access=None, refresh="rt_codex", expires_ms=None,
                      account_id="acct_codex", id_token="idt_old"):
    """官方 Codex 软件 auth.json：{auth_mode, tokens:{access_token,refresh_token,account_id,id_token}, last_refresh}。"""
    if access is None:
        access = _jwt(expires_ms if expires_ms is not None else int(time.time() * 1000) + 3600_000)
    data = {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": {"id_token": id_token, "access_token": access,
                   "refresh_token": refresh, "account_id": account_id},
        "last_refresh": "2026-09-04T15:32:19.495366636Z",
    }
    with open(path, "w") as f:
        json.dump(data, f)


def test_codex_default_path_is_official():
    """默认凭证路径为官方 Codex 软件路径。"""
    from gateway.credentials import DEFAULT_CREDENTIAL_PATH
    assert DEFAULT_CREDENTIAL_PATH == "~/.codex/auth.json"


def test_codex_format_headers_and_originator():
    """官方 Codex 格式：从 tokens 读 access/account_id，originator 用 codex_cli_rs，未过期不刷新。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_codex_cred(p)
        calls = []
        prov = OAuthRefreshProvider(p, account="openai-codex",
                                    refresh_impl=lambda r: calls.append(r) or ("x", "x", 1))
        _reset_cache()
        h = prov.auth_headers({})
        assert h["Authorization"].startswith("Bearer header."), h
        assert h["chatgpt-account-id"] == "acct_codex"
        assert h["originator"] == "codex_cli_rs"
        assert calls == [], "官方格式未过期不应触发刷新"
    _reset_cache()


def test_reconcile_current_account_updates_source():
    with tempfile.TemporaryDirectory() as d:
        original = (credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH)
        credentials.ACCOUNT_DIR = os.path.join(d, "accounts")
        credentials.CURRENT_ACCOUNT_FILE = os.path.join(d, "current-account")
        credentials.DEFAULT_CREDENTIAL_PATH = os.path.join(d, "auth.json")
        try:
            source = os.path.join(credentials.ACCOUNT_DIR, "work", "auth.json")
            os.makedirs(os.path.dirname(source), mode=0o700)
            _write_codex_cred(source, expires_ms=int(time.time() * 1000) + 100000)
            credentials.switch_account("work")
            with open(credentials.DEFAULT_CREDENTIAL_PATH, "w") as f:
                json.dump({"tokens": {"access_token": "new", "refresh_token": "r", "account_id": "id"}}, f)
            reconcile_current_account()
            assert open(source).read() == open(credentials.DEFAULT_CREDENTIAL_PATH).read()
        finally:
            credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH = original
            _reset_cache()


def test_import_pi_account_converts_and_activates():
    with tempfile.TemporaryDirectory() as d:
        original = (credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH)
        credentials.ACCOUNT_DIR = os.path.join(d, "accounts")
        credentials.CURRENT_ACCOUNT_FILE = os.path.join(d, "current-account")
        credentials.DEFAULT_CREDENTIAL_PATH = os.path.join(d, "auth.json")
        try:
            source = os.path.join(d, "pi-auth.json")
            with open(source, "w") as f:
                json.dump({"openai-codex": {"access": "a", "refresh": "r", "accountId": "id"}}, f)
            import_pi_account("personal", source)
            assert credentials.current_account_name() == "personal"
            with open(credentials.DEFAULT_CREDENTIAL_PATH) as f:
                assert json.load(f)["tokens"]["account_id"] == "id"
        finally:
            credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH = original
            _reset_cache()


def test_multi_account_refresh_syncs_source():
    with tempfile.TemporaryDirectory() as d:
        original = (credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH)
        account_dir = os.path.join(d, "accounts")
        credentials.ACCOUNT_DIR = account_dir
        credentials.CURRENT_ACCOUNT_FILE = os.path.join(d, "current-account")
        credentials.DEFAULT_CREDENTIAL_PATH = os.path.join(d, "auth.json")
        try:
            source = os.path.join(account_dir, "work", "auth.json")
            os.makedirs(os.path.dirname(source), mode=0o700)
            _write_codex_cred(source, expires_ms=int(time.time() * 1000) - 1000)
            credentials.switch_account("work")
            provider = OAuthRefreshProvider(
                credentials.DEFAULT_CREDENTIAL_PATH,
                refresh_impl=lambda r: (_jwt(int(time.time() * 1000) + 1800_000), "rt_synced", int(time.time() * 1000) + 1800_000, "idt_new"),
            )
            provider.get_access_token()
            with open(source) as f:
                assert json.load(f)["tokens"]["refresh_token"] == "rt_synced"
        finally:
            credentials.ACCOUNT_DIR, credentials.CURRENT_ACCOUNT_FILE, credentials.DEFAULT_CREDENTIAL_PATH = original
            _reset_cache()


def test_codex_format_expired_refresh_and_write_back():
    """官方 Codex 格式过期：按 JWT exp 判定，刷新后按原格式写回 tokens + id_token + last_refresh。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "auth.json")
        _write_codex_cred(p, expires_ms=int(time.time() * 1000) - 1000)
        seen = {}

        def fake_refresh(refresh):
            seen["refresh"] = refresh
            new_jwt = _jwt(int(time.time() * 1000) + 1800_000)
            return new_jwt, "rt_new", int(time.time() * 1000) + 1800_000, "idt_new"

        prov = OAuthRefreshProvider(p, account="openai-codex", refresh_impl=fake_refresh)
        _reset_cache()
        token = prov.get_access_token()
        assert token.startswith("header.")
        assert seen["refresh"] == "rt_codex"
        with open(p) as f:
            data = json.load(f)
        # 保持官方结构，其它字段不被破坏
        assert data["auth_mode"] == "chatgpt"
        assert data["tokens"]["refresh_token"] == "rt_new"
        assert data["tokens"]["id_token"] == "idt_new"
        assert data["tokens"]["access_token"] == token
        assert data["tokens"]["account_id"] == "acct_codex"
        assert data["last_refresh"] != "2026-09-04T15:32:19.495366636Z"
    _reset_cache()


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
