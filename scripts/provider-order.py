#!/usr/bin/env python3
"""上游供应商顺序的运行时切换 CLI（配合 gateway/dynamic_config.py）。

背景：provider.order 默认写在 settings.py，改它要蓝绿部署约 40s；突发 429 时
等不起。本工具把「当前生效的顺序」写进 Redis（cfg:model_override），网关 1s 内
读取生效，跨蓝绿双实例共享；reset 即回退代码默认值。

用法：
    provider-order.py list
    provider-order.py set or/dsv4f deepseek,alibaba,together --reason "PI 429"
    provider-order.py set or/dsv4f deepseek --allow-fallbacks false
    provider-order.py reset or/dsv4f --reason "PI 恢复"
    provider-order.py audit -n 10
    provider-order.py check or/dsv4f deepseek,alibaba      # 只校验不写

校验（默认开启，--no-verify 跳过）：实时拉 OpenRouter endpoints，确认每个
provider tag 存在、status 正常、且 max_completion_tokens 能覆盖叶子的 max_tokens。
最后一项是 2026-11-11 的教训：请求输出上限超过端点能力时，OpenRouter 会先按能力
过滤再按 order 排序，点名的供应商会被静默踢掉。

运行方式（项目 venv）：
    cd ~/proj/llm-gateway && .venv/bin/python scripts/provider-order.py ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gateway.settings import MODEL_CONFIGS  # noqa: E402
from gateway import dynamic_config as dc  # noqa: E402


def _endpoints(slug: str) -> list[dict]:
    url = f"https://openrouter.ai/api/v1/models/{slug}/endpoints"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    return (data.get("data") or {}).get("endpoints") or []


def _leaf_cfg(leaf: str) -> dict:
    cfg = MODEL_CONFIGS.get(leaf)
    if not cfg:
        known = ", ".join(sorted(k for k in MODEL_CONFIGS if "/" in k))
        raise SystemExit(f"未知叶子模型: {leaf}\n可选: {known}")
    return cfg


def verify(leaf: str, order: list[str]) -> None:
    """校验 order 里的每个 provider 对当前叶子可用；不通过直接退出。"""
    cfg = _leaf_cfg(leaf)
    slug = cfg.get("model_name")
    max_tokens = cfg.get("max_tokens")
    if not slug or "/" not in slug:
        raise SystemExit(f"{leaf} 不是 OpenRouter 模型（model_name={slug}），无需校验供应商")
    endpoints = _endpoints(slug)
    if not endpoints:
        raise SystemExit(f"OpenRouter 未返回 {slug} 的端点列表，无法校验")
    by_tag = {e.get("tag"): e for e in endpoints}
    problems = []
    for tag in order:
        ep = by_tag.get(tag)
        if not ep:
            problems.append(f"{tag}: 端点不存在")
            continue
        if str(ep.get("status")) not in ("0", "None"):
            problems.append(f"{tag}: status={ep.get('status')}（异常）")
        cap = ep.get("max_completion_tokens")
        if max_tokens and cap and cap < max_tokens:
            problems.append(f"{tag}: max_completion_tokens={cap} < 叶子 max_tokens={max_tokens}，会被能力过滤踢掉")
    if problems:
        avail = ", ".join(sorted(t for t in by_tag if by_tag[t].get("status") in (0, "0")))
        raise SystemExit("校验失败：\n  " + "\n  ".join(problems) + f"\n\n可用端点: {avail}")


def cmd_list(args) -> None:
    overrides = dc.list_overrides()
    rows = []
    for leaf, cfg in sorted(MODEL_CONFIGS.items()):
        is_alias = bool(cfg.get("candidates"))
        is_or_leaf = cfg.get("channel") == "openrouter" and "/" in leaf
        if not (is_alias or is_or_leaf):
            continue
        static = ((cfg.get("extra_body") or {}).get("provider") or {}).get("order")
        ov = overrides.get(leaf)
        if not static and not ov:
            continue
        rows.append((leaf, static, ov))
    if not rows:
        print("没有带 provider.order 的 OpenRouter 叶子")
        return
    for leaf, static, ov in rows:
        print(f"\n{leaf}")
        print(f"  代码默认: {static}")
        if ov:
            if ov.get("schedule"):
                cur = dc.get_override(leaf) or {}
                print(f"  生效覆盖: 时段表（当前槽位 {cur.get('slot')}）")
                for win, slot in ov["schedule"].items():
                    print(f"    {win}: order={slot.get('order')} weights={slot.get('weights')}")
            else:
                extra = "" if "allow_fallbacks" not in ov else f"  allow_fallbacks={ov['allow_fallbacks']}"
                print(f"  生效覆盖: {ov.get('order')}{extra}")
            print(f"             by={ov.get('by')} at={ov.get('at')} reason={ov.get('reason') or '-'}")
        else:
            print("  生效覆盖: （无，使用默认）")


def cmd_set(args) -> None:
    order = [t.strip() for t in args.order.split(",") if t.strip()]
    if not order:
        raise SystemExit("order 不能为空，例：deepseek,alibaba,together")
    if args.verify:
        verify(args.leaf, order)
        print(f"校验通过：{len(order)} 个端点均可用")
    af = None if args.allow_fallbacks is None else args.allow_fallbacks.lower() == "true"
    payload = dc.set_override(args.leaf, order, af, by=args.by, reason=args.reason)
    print(f"已写入覆盖 {args.leaf}: {json.dumps(payload, ensure_ascii=False)}")
    print("网关将在 1s 内生效（跨蓝绿共享）；确认稳定后用 --persist 提示写回代码。")
    if args.persist:
        _print_persist(args.leaf, order, af)


def cmd_schedule(args) -> None:
    spec = args.spec
    if os.path.exists(spec):
        with open(spec, encoding="utf-8") as f:
            spec = f.read()
    try:
        schedule = json.loads(spec)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"schedule 不是合法 JSON: {exc}")
    payload = dc.set_override(args.leaf, schedule=schedule, by=args.by, reason=args.reason)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("网关 1s 内生效；provider-order list 可看当前命中的槽位。")


def cmd_reset(args) -> None:
    removed = dc.reset_override(args.leaf, by=args.by, reason=args.reason)
    print(("已删除覆盖，回退代码默认" if removed else "该叶子没有覆盖，已在用代码默认") + f": {args.leaf}")


def cmd_audit(args) -> None:
    items = dc.audit_log(args.n)
    if not items:
        print("暂无变更记录")
        return
    for it in items:
        print(f"{it.get('at', '?')}  {it.get('action', '?'):5}  {it.get('leaf', '?')}  "
              f"{it.get('order') or ''}  by={it.get('by') or '-'}  {it.get('reason') or ''}")


def cmd_check(args) -> None:
    order = [t.strip() for t in args.order.split(",") if t.strip()]
    verify(args.leaf, order)
    print(f"校验通过：{len(order)} 个端点均可用")


def _print_persist(leaf: str, order: list[str], af: bool | None) -> None:
    provider = {"order": order, "allow_fallbacks": False if af is None else af}
    print("\n写回 settings.py（长期值应进 git，避免配置只活在 Redis）：")
    print(f'  "{leaf}": ... "extra_body": {{"provider": {json.dumps(provider, ensure_ascii=False)}}} ...')
    print("改完跑 tests + scripts/deploy.sh --yes，再执行 reset 删除 Redis 覆盖。")


def main() -> None:
    p = argparse.ArgumentParser(description="运行时切换 OpenRouter 上游顺序")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="查看代码默认与当前覆盖")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("set", help="写入覆盖")
    sp.add_argument("leaf")
    sp.add_argument("order", help="逗号分隔的 provider tag，按优先级")
    sp.add_argument("--allow-fallbacks", choices=["true", "false"])
    sp.add_argument("--reason", default="")
    sp.add_argument("--by", default=os.environ.get("USER", "agent"))
    sp.add_argument("--no-verify", dest="verify", action="store_false")
    sp.add_argument("--persist", action="store_true", help="打印写回 settings.py 的提示")
    sp.set_defaults(func=cmd_set, verify=True)

    sp = sub.add_parser("schedule", help="写入按本地时段的覆盖（JSON 或文件）")
    sp.add_argument("leaf")
    sp.add_argument("spec", help='JSON 文本或文件路径，例：{"22:00-08:00":{"order":["alibaba"]},"_default":{"order":["primeintellect"]}}')
    sp.add_argument("--reason", default="")
    sp.add_argument("--by", default=os.environ.get("USER", "agent"))
    sp.set_defaults(func=cmd_schedule)

    sp = sub.add_parser("reset", help="删除覆盖，回退代码默认")
    sp.add_argument("leaf")
    sp.add_argument("--reason", default="")
    sp.add_argument("--by", default=os.environ.get("USER", "agent"))
    sp.set_defaults(func=cmd_reset)

    sp = sub.add_parser("audit", help="查看最近变更")
    sp.add_argument("-n", type=int, default=20)
    sp.set_defaults(func=cmd_audit)

    sp = sub.add_parser("check", help="只校验不写入")
    sp.add_argument("leaf")
    sp.add_argument("order")
    sp.set_defaults(func=cmd_check)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
