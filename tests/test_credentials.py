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

from gateway.credentials import OAuthRefreshProvider, _token_cache  # noqa: E402


def _write_cred(path, *, access="acc_old", refresh="rt_old", expires=None, account_id="acct_1"):
    cred = {"type": "oauth", "access": access, "refresh": refresh,
            "expires": expires if expires is not None else int(time.time() * 1000) + 3600_000,
            "accountId": account_id}
    with open(path, "w") as f:
        json.dump({"openai-codex": cred}, f)


def _reset_cache():
    _token_cache.update(expires=0, access="", account_id="")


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
