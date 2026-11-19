#!/usr/bin/env python3
"""route：查看/覆盖模型路由的有序时段表（PROP-090）。

用法：
  route show dsf [--at 23:00]
  route set dsf --slot 22:00-08:00 or-ali,ds/flash --ttl 2h --reason "PI 429"
  route set dsf or-ali,ds/flash --ttl 30m          # 覆盖所有时段（仅 _default）
  route reset dsf
  route list
  route audit
  route reset-health or-ali/dsf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway import dynamic_config as dyn  # noqa: E402
from gateway.modelcfg import ENDPOINTS, ROUTES  # noqa: E402
from gateway import resolver  # noqa: E402
from gateway import upstream_health as uh  # noqa: E402


def _ttl_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip().lower()
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if value[-1] in units:
        return float(value[:-1]) * units[value[-1]]
    return float(value)


def _now_at(value: str | None) -> float:
    if not value:
        return time.time()
    hh, mm = value.split(":")
    now = time.localtime()
    return time.mktime((now.tm_year, now.tm_mon, now.tm_mday, int(hh), int(mm), 0, 0, 0, -1))


def _names(arg: str) -> list[str]:
    names = [n.strip() for n in arg.split(",") if n.strip()]
    if not names:
        raise SystemExit("端点列表为空")
    return names


def cmd_show(args) -> int:
    name = args.route
    if name not in ROUTES:
        if name in ENDPOINTS:
            print(f"{name} 是端点（单请求直接调用即可）")
            return 0
        raise SystemExit(f"未知路由: {name}")
    now = _now_at(args.at)
    names, prefix = resolver._route_names(name, now)
    schedule = dyn.get_route_schedule(name, now) or ROUTES[name].get("schedule") or {}
    slot = resolver._pick_slot(schedule, now)
    print(f"{name}  now={time.strftime('%H:%M', time.localtime(now))}  {prefix}".strip())
    if not names:
        print("  (空：当前时段没有可用端点)")
        return 0
    for i, ep in enumerate(names):
        state = "ok" if uh.is_endpoint_healthy(ep) else "COOLING"
        print(f"  {i}: {ep:28} {state}")
    override = dyn.get_route_override(name, now)
    if override:
        left = int(override.get("expires_at") or 0) - int(now)
        ttl = f"  ttl={left}s" if left > 0 else ""
        print(f"  override by={override.get('by') or '-'} reason={override.get('reason') or '-'}{ttl}")
    return 0


def cmd_set(args) -> int:
    name = args.route
    route = ROUTES.get(name)
    if not route:
        raise SystemExit(f"未知路由: {name}")
    if "derived_from" in route:
        raise SystemExit(f"{name} 是 {route['derived_from']} 的投影，没有独立顺序；请改 {route['derived_from']}")
    names = _names(args.order)
    for ep in names:
        if ep not in ENDPOINTS:
            raise SystemExit(f"未知端点: {ep}")
        if ENDPOINTS[ep].get("family") != ENDPOINTS[names[0]].get("family"):
            raise SystemExit(f"混入其它模型族: {ep}")
    base = dyn.get_route_schedule(name) or dict(route.get("schedule") or {})
    if args.slot:
        schedule = dict(base)
        schedule[args.slot] = names
        schedule.setdefault("_default", list(base.get("_default") or names))
    else:
        schedule = {"_default": names}
    dyn.set_route_override(
        name, schedule, ttl=_ttl_seconds(args.ttl),
        by=os.environ.get("USER", "route-cli"), reason=args.reason or "",
    )
    print(f"已写入 {name}: {json.dumps(schedule, ensure_ascii=False)}"
          + (f"  ttl={args.ttl}" if args.ttl else ""))
    return 0


def cmd_reset(args) -> int:
    removed = dyn.reset_route_override(
        args.route, by=os.environ.get("USER", "route-cli"), reason=args.reason or "",
    )
    print(f"{args.route}: {'已回退' if removed else '没有覆盖'}")
    return 0


def cmd_list(_args) -> int:
    data = dyn.list_route_overrides()
    if not data:
        print("(无路由覆盖)")
        return 0
    for name, payload in sorted(data.items()):
        print(f"{name}: {json.dumps(payload, ensure_ascii=False)}")
    return 0


def cmd_audit(args) -> int:
    for item in dyn.route_audit_log(args.limit):
        print(json.dumps(item, ensure_ascii=False))
    return 0


def cmd_reset_health(args) -> int:
    if args.route not in ENDPOINTS:
        raise SystemExit(f"未知端点: {args.route}")
    uh.mark_endpoint_success(args.route)
    print(f"{args.route}: 健康状态已重置")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="route")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("show", help="查看路由当前时段的解析结果")
    s.add_argument("route")
    s.add_argument("--at", help="按 HH:MM 查看（默认当前时间）")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("set", help="写路由覆盖（下一请求生效）")
    s.add_argument("route")
    s.add_argument("order", help="逗号分隔的端点列表")
    s.add_argument("--slot", help="只覆盖该时段，如 22:00-08:00")
    s.add_argument("--ttl", help="有效期，如 30m/2h/1d；不填则长期有效")
    s.add_argument("--reason", default="")
    s.set_defaults(func=cmd_set)

    s = sub.add_parser("reset", help="回退路由覆盖")
    s.add_argument("route")
    s.add_argument("--reason", default="")
    s.set_defaults(func=cmd_reset)

    s = sub.add_parser("list", help="列出全部路由覆盖")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("audit", help="路由覆盖审计")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("reset-health", help="重置某端点冷却")
    s.add_argument("route")
    s.set_defaults(func=cmd_reset_health)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
