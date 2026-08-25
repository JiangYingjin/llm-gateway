#!/usr/bin/env bash
# green 实例入口：仅启动 UDS 服务，不触碰浮动 symlink（/run/llm-gateway.sock 由 deploy/rollback 权威控制）
# 启动后异步自愈浮动入口（active 条件，见 ensure-active-symlink.sh；不改变 exec 信号语义）
( sleep 5; exec bash "$(dirname "$0")/ensure-active-symlink.sh" ) &
exec /opt/llm-gateway/.venv/bin/python -m uvicorn gateway.app:app \
  --uds /run/llm-gateway-green.sock --workers 2 --limit-max-requests 10000
