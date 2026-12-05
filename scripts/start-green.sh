#!/usr/bin/env bash
# green 实例入口：仅启动 UDS 服务，不触碰浮动 symlink（/run/llm-gateway.sock 由 deploy/rollback 权威控制）
# 启动后异步对齐浮动入口（生命周期钩子：等 sock 就绪 + OpenResty 确定后一次性对齐，不改变 exec 信号语义）
export GATEWAY_INSTANCE=green
GATEWAY_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GATEWAY_VERSION="$(git -C "$GATEWAY_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
( exec bash "$(dirname "$0")/ensure-active-symlink.sh" /run/llm-gateway-green.sock ) &
exec "${PYTHON_BIN:-$GATEWAY_ROOT/.venv/bin/python}" -m uvicorn gateway.app:app \
  --uds /run/llm-gateway-green.sock --workers 2 --limit-max-requests 10000 \
  --timeout-graceful-shutdown 30
