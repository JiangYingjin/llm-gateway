#!/usr/bin/env bash
# deploy.sh — 安全的蓝绿部署：自动检测 active 实例，部署到 standby
set -euo pipefail

DEPLOY_DIR="/opt/llm-gateway"

# 自动检测当前 active 实例（从 symlink 读取，无需手工指定）
ACTIVE_SOCK=$(readlink /run/llm-gateway.sock 2>/dev/null || echo "/run/llm-gateway-blue.sock")

if [ "$ACTIVE_SOCK" = "/run/llm-gateway-blue.sock" ]; then
    ACTIVE_NAME="llm-gateway-blue"
    STANDBY_SOCK="/run/llm-gateway-green.sock"
    STANDBY_NAME="llm-gateway-green"
else
    ACTIVE_NAME="llm-gateway-green"
    STANDBY_SOCK="/run/llm-gateway-blue.sock"
    STANDBY_NAME="llm-gateway-blue"
fi

# 命令行参数可强制覆盖（紧急情况用）
if [ $# -ge 1 ] && [ -n "$1" ]; then
    STANDBY_SOCK="$1"
    STANDBY_NAME="llm-gateway-$([ "$STANDBY_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "blue" || echo "green")"
fi

echo "=== 蓝绿部署 ==="
echo "  当前 active: $ACTIVE_NAME ($ACTIVE_SOCK)"
echo "  目标 standby: $STANDBY_NAME ($STANDBY_SOCK)"
echo ""

cd "$DEPLOY_DIR"
if ! git diff --quiet HEAD 2>/dev/null; then
    echo "⚠️  有未提交的变更"
    read -p "继续部署？[y/N] " -r
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then exit 1; fi
fi

echo "启动 $STANDBY_NAME..."
pm2 start "$DEPLOY_DIR/pm2/$STANDBY_NAME.json" 2>/dev/null || pm2 restart "$STANDBY_NAME"
sleep 2

echo ""
echo "=== 验收 ==="
echo "  → GET /v1/models"
status=$(curl -s --unix-socket "$STANDBY_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
if [ "$status" != "200" ]; then echo "  ❌ (HTTP $status)"; exit 1; fi; echo "  ✅"

echo "  → POST /v1/chat/completions"
resp=$(curl -s --unix-socket "$STANDBY_SOCK" --max-time 15 -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer ${GATEWAY_API_KEY}" \
  -d '{"model":"jyj.cx/flash:or","messages":[{"role":"user","content":"hi"}],"stream":false}' 2>/dev/null)
echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['choices'][0]['message']['content'], 'empty'; print('  ✅')" 2>/dev/null || { echo "  ❌ 对话失败"; exit 1; }

echo ""
echo "✅ 验收全部通过 — active ($ACTIVE_NAME) 不受影响，可随时放弃切换"
read -p "是否切换流量到 $STANDBY_NAME？[y/N] " -r
if [[ ! $REPLY =~ ^[Yy]$ ]]; then echo "放弃切换"; exit 0; fi

# 切换：OpenResty upstream + UDS symlink + reload
sed -i "s|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
ln -sf "$STANDBY_SOCK" /run/llm-gateway.sock
openresty -s reload
echo "✅ 流量已切换到 $STANDBY_NAME"

# 停止旧 active（延迟一下确认新实例正常）
sleep 2
pm2 stop "$ACTIVE_NAME"
pm2 save

echo ""
echo "=== 完成 ==="
echo "  active:  $STANDBY_NAME ($STANDBY_SOCK)"
echo "  standby: $ACTIVE_NAME (已停止，修复后可重新部署)"
