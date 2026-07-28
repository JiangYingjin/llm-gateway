#!/usr/bin/env bash
# rollback.sh — 回滚到上一个 active 实例
set -euo pipefail

ROLLBACK_PORT="${1:-8031}"
STANDBY_PORT=$([ "$ROLLBACK_PORT" = "8031" ] && echo "8032" || echo "8031")
ROLLBACK_NAME="llm-gateway-$([ "$ROLLBACK_PORT" = "8031" ] && echo "blue" || echo "green")"
STANDBY_NAME="llm-gateway-$([ "$STANDBY_PORT" = "8031" ] && echo "blue" || echo "green")"

echo "=== 回滚到 $ROLLBACK_NAME ($ROLLBACK_PORT) ==="
pm2 start "/opt/llm-gateway/pm2/llm-gateway-$([ "$ROLLBACK_PORT" = "8031" ] && echo "blue" || echo "green").json" 2>/dev/null || true
sleep 2
sed -i "s/server 127.0.0.1:$STANDBY_PORT;/server 127.0.0.1:$ROLLBACK_PORT;/" /etc/openresty/conf/stream.d/llm.conf
openresty -s reload
pm2 stop "$STANDBY_NAME"
echo "✅ 已回滚到 $ROLLBACK_NAME ($ROLLBACK_PORT)"
