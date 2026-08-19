#!/usr/bin/env bash
# deploy.sh — 安全的蓝绿部署：自动检测 active 实例，部署到 standby
#
# 用法：
#   deploy.sh                交互式（默认）：部署 → 验收 → 询问是否切换
#   deploy.sh --yes|-y       非交互（Agent 使用）：自动部署 + 验收 + 切换，遇未提交变更也继续
#   deploy.sh --no-switch    只部署 + 验收，不切换流量（可配合 --yes）
#   deploy.sh <standby.sock> 紧急覆盖 standby 实例（可选，位置参数）
set -euo pipefail

DEPLOY_DIR="/opt/llm-gateway"
YES=0
NO_SWITCH=0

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

# 参数解析：选项 + 可选位置参数（standby socket 覆盖）
while [ $# -gt 0 ]; do
    case "$1" in
        -y|--yes) YES=1 ;;
        --no-switch) NO_SWITCH=1 ;;
        *)
            STANDBY_SOCK="$1"
            STANDBY_NAME="llm-gateway-$([ "$STANDBY_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "blue" || echo "green")"
            ;;
    esac
    shift
done

# 交互确认；--yes 时自动通过
confirm() {
    local msg="$1"
    if [ "$YES" = "1" ]; then
        echo "$msg → 已自动确认（--yes）"
        return 0
    fi
    read -p "$msg [y/N] " -r
    [[ $REPLY =~ ^[Yy]$ ]]
}

echo "=== 蓝绿部署 ==="
echo "  当前 active: $ACTIVE_NAME ($ACTIVE_SOCK)"
echo "  目标 standby: $STANDBY_NAME ($STANDBY_SOCK)"
echo "  模式: $([ "$YES" = 1 ] && echo "非交互(--yes)" || echo "交互") $([ "$NO_SWITCH" = 1 ] && echo "+ 不切换(--no-switch)" || true)"
echo ""

cd "$DEPLOY_DIR"
if ! git diff --quiet HEAD 2>/dev/null; then
    echo "⚠️  有未提交的变更"
    if ! confirm "继续部署？"; then exit 1; fi
fi

echo "启动 $STANDBY_NAME..."
pm2 start "$DEPLOY_DIR/pm2/$STANDBY_NAME.json" 2>/dev/null || pm2 restart "$STANDBY_NAME"
sleep 2

echo ""
echo "=== 验收 ==="
echo "  → GET /v1/models"
status=$(curl -s --unix-socket "$STANDBY_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
if [ "$status" != "200" ]; then echo "  ❌ (HTTP $status)"; exit 1; fi; echo "  ✅"

check_chat() {
    local label="$1" model="$2"
    echo "  → POST /v1/chat/completions ($label: $model)"
    resp=$(curl -s --unix-socket "$STANDBY_SOCK" --max-time 60 -X POST http://localhost/v1/chat/completions \
        -H "Content-Type: application/json" -H "Authorization: Bearer ${GATEWAY_API_KEY}" \
        -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"reply with exactly: OK\"}],\"stream\":false}" 2>/dev/null)
    echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['choices'][0]['message']['content'], 'empty'; print('  ✅')" 2>/dev/null || { echo "  ❌ 对话失败"; exit 1; }
}

check_chat "or" "jyj.cx/flash:or"
check_chat "ds" "ds/flash:none"

echo ""
echo "✅ 验收全部通过 — active ($ACTIVE_NAME) 不受影响"

if [ "$NO_SWITCH" = "1" ]; then
    ln -sf "$ACTIVE_SOCK" /run/llm-gateway.sock
    echo "（--no-switch）不切换流量，standby $STANDBY_NAME 已就绪；浮动入口保持指向 $ACTIVE_NAME"
    exit 0
fi
if ! confirm "是否切换流量到 $STANDBY_NAME？"; then echo "放弃切换"; exit 0; fi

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
