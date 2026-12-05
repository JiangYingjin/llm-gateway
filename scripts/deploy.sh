#!/usr/bin/env bash
# 统一蓝绿部署主入口；逻辑在 ~/.agents/scripts/bluegreen/bluegreen.py。
set -euo pipefail
GATEWAY_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "${BLUEGREEN_BIN:-bluegreen.py}" deploy \
  --profile "$GATEWAY_ROOT/deploy/bluegreen.json" "$@"
