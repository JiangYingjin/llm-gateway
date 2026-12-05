#!/usr/bin/env bash
set -euo pipefail
GATEWAY_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "${BLUEGREEN_BIN:-bluegreen.py}" rollback \
  --profile "$GATEWAY_ROOT/deploy/bluegreen.json" "$@"
