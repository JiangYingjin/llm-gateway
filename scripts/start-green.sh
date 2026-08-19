#!/usr/bin/env bash
# green 实例入口：仅启动 UDS 服务，不触碰浮动 symlink（/run/llm-gateway.sock 由 deploy/rollback 权威控制）
exec /opt/llm-gateway/.venv/bin/python -m uvicorn gateway.app:app \
  --uds /run/llm-gateway-green.sock --workers 2 --limit-max-requests 10000
