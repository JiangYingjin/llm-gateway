#!/usr/bin/env bash
set -euo pipefail
exec python3 /opt/agents/scripts/bluegreen/bluegreen.py rollback \
  --profile /opt/llm-gateway/deploy/bluegreen.json "$@"
