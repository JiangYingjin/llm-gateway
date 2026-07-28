#!/usr/bin/env bash
set -euo pipefail

ROLLBACK_SOCK="${1:-/run/llm-gateway-blue.sock}"
CURRENT_SOCK=$([ "$ROLLBACK_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "/run/llm-gateway-green.sock" || echo "/run/llm-gateway-blue.sock")
ROLLBACK_NAME="llm-gateway-$([ "$ROLLBACK_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "blue" || echo "green")"
CURRENT_NAME="llm-gateway-$([ "$CURRENT_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "blue" || echo "green")"

echo "=== 回滚到 $ROLLBACK_NAME ==="
pm2 start "/opt/llm-gateway/pm2/$ROLLBACK_NAME.json" 2>/dev/null || true
sleep 2
sed -i "s|$(echo "$CURRENT_SOCK" | sed 's|/|\\/|g')|$(echo "$ROLLBACK_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
ln -sf "$ROLLBACK_SOCK" /run/llm-gateway.sock
openresty -s reload
pm2 stop "$CURRENT_NAME"
echo "✅ 已回滚到 $ROLLBACK_NAME"
