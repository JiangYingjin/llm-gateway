#!/usr/bin/env python3
"""管理多个官方 Codex OAuth 账户。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.credentials import (
    DEFAULT_CREDENTIAL_PATH,
    account_auth_path,
    current_account_name,
    import_current_account,
    import_pi_account,
    list_account_names,
    switch_account,
)


def _account_id(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return str((data.get("tokens") or {}).get("account_id") or "unknown")
    except (OSError, ValueError, TypeError):
        return "invalid"


def cmd_list(_args):
    current = current_account_name()
    for name in list_account_names():
        marker = " *" if name == current else ""
        print(f"{name}\taccount_id={_account_id(account_auth_path(name))}{marker}")


def cmd_status(_args):
    current = current_account_name()
    print(f"current={current or '未设置'}")
    print(f"current_file={DEFAULT_CREDENTIAL_PATH}")
    if current:
        print(f"account_file={account_auth_path(current)}")
        print(f"account_id={_account_id(account_auth_path(current))}")


def cmd_use(args):
    switch_account(args.name)
    print(f"已切换到 {args.name}")


def cmd_import(args):
    import_current_account(args.name)
    print(f"已导入当前凭证为 {args.name}")


def cmd_login(args):
    pi = os.environ.get("PI_BIN", "pi")
    with tempfile.TemporaryDirectory(prefix="codex-account-pi-") as agent_dir:
        env = {**os.environ, "PI_CODING_AGENT_DIR": agent_dir}
        result = subprocess.run([pi], env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Pi 登录失败，退出码: {result.returncode}")
        source = os.path.join(agent_dir, "auth.json")
        if not os.path.isfile(source):
            raise RuntimeError("Pi 登录完成后未找到 auth.json")
        import_pi_account(args.name, source)
    print(f"已登录并登记账户 {args.name}")


def cmd_refresh(_args):
    from gateway.credentials import OAuthRefreshProvider

    name = current_account_name()
    if not name:
        raise ValueError("尚未设置当前账户")
    provider = OAuthRefreshProvider(DEFAULT_CREDENTIAL_PATH, account="openai-codex")
    provider.force_refresh()
    print(f"已刷新 {name}")


def main():
    parser = argparse.ArgumentParser(description="管理 Codex 多账户凭证")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出账户")
    sub.add_parser("status", help="查看当前账户")
    use = sub.add_parser("use", help="切换账户")
    use.add_argument("name")
    imp = sub.add_parser("import", help="把当前 auth.json 导入账户目录")
    imp.add_argument("name")
    sub.add_parser("refresh", help="刷新当前账户")
    login = sub.add_parser("login", help="通过 Pi 登录并登记新账户")
    login.add_argument("name")
    args = parser.parse_args()
    try:
        {"list": cmd_list, "status": cmd_status, "use": cmd_use, "import": cmd_import, "refresh": cmd_refresh, "login": cmd_login}[args.command](args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
