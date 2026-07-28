#!/usr/bin/env bash
ln -sf /run/llm-gateway-green.sock /run/llm-gateway.sock 2>/dev/null
exec /opt/llm-gateway/.venv/bin/python -m uvicorn gateway.app:app \
  --uds /run/llm-gateway-green.sock --workers 2 --limit-max-requests 10000
