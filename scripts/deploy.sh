#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="/opt/llm-gateway"
ACTIVE_SOCK="${1:-/run/llm-gateway-blue.sock}"
STANDBY_SOCK="${2:-/run/llm-gateway-green.sock}"
ACTIVE_NAME="llm-gateway-blue"
STANDBY_NAME="llm-gateway-green"

if [ "$ACTIVE_SOCK" = "/run/llm-gateway-green.sock" ]; then
    ACTIVE_NAME="llm-gateway-green"
    STANDBY_NAME="llm-gateway-blue"
fi

echo "=== 部署到 $STANDBY_NAME ==="

cd "$DEPLOY_DIR"
if ! git diff --quiet HEAD 2>/dev/null; then
    echo "⚠️  有未提交的变更"
    read -p "继续部署？[y/N] " -r
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then exit 1; fi
fi

echo "启动 $STANDBY_NAME..."
pm2 start "$DEPLOY_DIR/pm2/$([ "$ACTIVE_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "llm-gateway-green" || echo "llm-gateway-blue").json" 2>/dev/null || pm2 restart "$STANDBY_NAME"
sleep 2

echo "=== 验收 ==="
echo "  → GET /v1/models (UDS)"
status=$(curl -s --unix-socket "$STANDBY_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
if [ "$status" != "200" ]; then echo "  ❌ (HTTP $status)"; exit 1; fi; echo "  ✅"

echo "  → POST /v1/chat/completions"
resp=$(curl -s --unix-socket "$STANDBY_SOCK" --max-time 15 -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer ${GATEWAY_API_KEY}" \
  -d '{"model":"jyj.cx/flash:or","messages":[{"role":"user","content":"hi"}],"stream":false}' 2>/dev/null)
echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['choices'][0]['message']['content'], 'empty'; print('  ✅')" 2>/dev/null || { echo "  ❌ chat completion failed"; exit 1; }

echo ""
echo "✅ 验收全部通过"
read -p "是否切换流量？[y/N] " -r
if [[ ! $REPLY =~ ^[Yy]$ ]]; then echo "放弃切换"; exit 0; fi

sed -i "s|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
ln -sf "$STANDBY_SOCK" /run/llm-gateway.sock
openresty -s reload; echo "✅ 切换完成"
pm2 stop "$ACTIVE_NAME"

echo "=== 完成 ==="
echo "  active:  $STANDBY_NAME ($STANDBY_SOCK)"
echo "  standby: $ACTIVE_NAME (已停止)"
