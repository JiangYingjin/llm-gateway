#!/usr/bin/env bash
# rollback.sh — 回滚到上一个版本：自动检测当前 active，回滚到另一个（含一致性守卫）
set -euo pipefail

CURRENT_SOCK=$(readlink /run/llm-gateway.sock 2>/dev/null || echo "")
if [ -z "$CURRENT_SOCK" ]; then
    echo "❌ 无法检测当前 active 实例（/run/llm-gateway.sock 不存在）"
    echo "用法: bash scripts/rollback.sh /run/llm-gateway-blue.sock"
    exit 1
fi

if [ "$CURRENT_SOCK" = "/run/llm-gateway-blue.sock" ]; then
    CURRENT_NAME="llm-gateway-blue"
    ROLLBACK_SOCK="/run/llm-gateway-green.sock"
    ROLLBACK_NAME="llm-gateway-green"
else
    CURRENT_NAME="llm-gateway-green"
    ROLLBACK_SOCK="/run/llm-gateway-blue.sock"
    ROLLBACK_NAME="llm-gateway-blue"
fi

# 命令行参数可覆盖
if [ $# -ge 1 ] && [ -n "$1" ]; then
    ROLLBACK_SOCK="$1"
    ROLLBACK_NAME="llm-gateway-$([ "$ROLLBACK_SOCK" = "/run/llm-gateway-blue.sock" ] && echo "blue" || echo "green")"
fi

echo "=== 回滚 ==="
echo "  当前 active: $CURRENT_NAME ($CURRENT_SOCK)"
echo "  目标 rollback: $ROLLBACK_NAME ($ROLLBACK_SOCK)"
echo ""

# 启动目标实例（kill_timeout 解决竞态），等待健康
pm2 delete "$ROLLBACK_NAME" 2>/dev/null || true
pm2 start "/opt/llm-gateway/pm2/$ROLLBACK_NAME.json"
echo "  → 等待就绪（最长 30s）"
for i in $(seq 1 30); do
    if [ -S "$ROLLBACK_SOCK" ]; then
        status=$(curl -s --unix-socket "$ROLLBACK_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
        if [ "$status" = "200" ]; then echo "    ✅ 就绪"; break; fi
    fi
    sleep 1
    if [ "$i" = "30" ]; then echo "    ❌ 目标实例 30s 未就绪，放弃回滚"; exit 1; fi
done

# 切换：OpenResty upstream + symlink + reload
sed -i "s|$(echo "$CURRENT_SOCK" | sed 's|/|\\/|g')|$(echo "$ROLLBACK_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
ln -sf "$ROLLBACK_SOCK" /run/llm-gateway.sock
openresty -s reload

# 一致性守卫
sleep 1
NEW_SYMLINK=$(readlink /run/llm-gateway.sock)
NEW_OPENRESTY=$(grep -oP 'server\s+unix:\K[^;]+' /etc/openresty/conf/stream.d/llm.conf 2>/dev/null | head -1)
if [ "$NEW_SYMLINK" != "$ROLLBACK_SOCK" ] || [ "$NEW_OPENRESTY" != "$ROLLBACK_SOCK" ]; then
    echo "❌ 一致性校验失败，恢复原状"
    sed -i "s|$(echo "$ROLLBACK_SOCK" | sed 's|/|\\/|g')|$(echo "$CURRENT_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
    ln -sf "$CURRENT_SOCK" /run/llm-gateway.sock
    openresty -s reload
    exit 1
fi
pm2 stop "$CURRENT_NAME"
pm2 save
echo "✅ 已回滚到 $ROLLBACK_NAME"
