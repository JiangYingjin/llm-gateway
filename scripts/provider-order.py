#!/usr/bin/env python3
"""已弃用：provider.order 覆盖层已被 PROP-090 的 cfg:route 取代。

请使用：
  python3 scripts/route.py show dsf
  python3 scripts/route.py set dsf --slot 22:00-08:00 or-ali,ds/flash --ttl 2h
  python3 scripts/route.py reset dsf
"""
import sys

print(
    "provider-order 已弃用：请使用 scripts/route.py（show/set/reset/list/audit）。",
    file=sys.stderr,
)
raise SystemExit(2)
