#!/usr/bin/env bash
# 统一蓝绿部署主入口；逻辑在 ~/.agents/scripts/bluegreen/bluegreen.py。
set -euo pipefail
exec python3 /opt/agents/scripts/bluegreen/bluegreen.py deploy \
  --profile /opt/llm-gateway/deploy/bluegreen.json "$@"
