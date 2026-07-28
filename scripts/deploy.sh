#!/usr/bin/env bash
# deploy.sh — 部署到 standby 实例 → 验收 → 切换 → 停止旧实例
set -euo pipefail

DEPLOY_DIR="/opt/llm-gateway"
ACTIVE_PORT="${1:-8031}"
STANDBY_PORT="${2:-8032}"
ACTIVE_NAME="llm-gateway-blue"
STANDBY_NAME="llm-gateway-green"

if [ "$ACTIVE_PORT" = "8032" ]; then
    ACTIVE_NAME="llm-gateway-green"
    STANDBY_NAME="llm-gateway-blue"
fi

echo "=== 部署到 $STANDBY_NAME ($STANDBY_PORT) ==="

cd "$DEPLOY_DIR"
if ! git diff --quiet HEAD 2>/dev/null; then
    echo "⚠️  有未提交的变更"
    read -p "继续部署？[y/N] " -r
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then exit 1; fi
fi

echo "启动 $STANDBY_NAME..."
pm2 start "$DEPLOY_DIR/pm2/llm-gateway-$([ "$ACTIVE_PORT" = "8031" ] && echo "green" || echo "blue").json" 2>/dev/null || pm2 restart "$STANDBY_NAME"
sleep 2

echo "=== 验收 ==="
for ep in "GET http://127.0.0.1:$STANDBY_PORT/v1/models"; do
    method="${ep%% *}"; url="${ep#* }"
    echo "  → $method $url"
    status=$(curl -s -o /dev/null -w "%{http_code}" -X "$method" "$url" 2>/dev/null || echo "000")
    if [ "$status" != "200" ]; then echo "  ❌ (HTTP $status)"; exit 1; fi
    echo "  ✅"
done

echo "  → POST /v1/chat/completions"
resp=$(curl -s --max-time 15 -X POST "http://127.0.0.1:$STANDBY_PORT/v1/chat/completions" \
  -H "Content-Type: application/json" -H "Authorization: Bearer ${GATEWAY_API_KEY}" \
  -d '{"model":"jyj.cx/flash:or","messages":[{"role":"user","content":"hi"}],"stream":false}' 2>/dev/null)
echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['choices'][0]['message']['content'], 'empty'; print('  ✅')" 2>/dev/null || { echo "  ❌ chat completion failed"; exit 1; }

echo ""
echo "✅ 验收全部通过"
read -p "是否切换流量到 $STANDBY_PORT？[y/N] " -r
if [[ ! $REPLY =~ ^[Yy]$ ]]; then echo "放弃切换"; exit 0; fi

sed -i "s/server 127.0.0.1:$ACTIVE_PORT;/server 127.0.0.1:$STANDBY_PORT;/" /etc/openresty/conf/stream.d/llm.conf
openresty -s reload; echo "✅ 切换完成"
pm2 stop "$ACTIVE_NAME"

echo "=== 完成 ==="
echo "  active:  $STANDBY_NAME ($STANDBY_PORT)"
echo "  standby: $ACTIVE_NAME (已停止)"
