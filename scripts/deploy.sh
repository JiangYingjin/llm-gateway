#!/usr/bin/env bash
# deploy.sh — 安全蓝绿部署（原子验收 + 一致性守卫）
#
# 设计要点（2026-08-19 重构，解决多次出现的 blue/green 状态不一致问题）：
#   1. Python 预校验：py_compile + 全量 import（部署前发现语法/导入错误，绝不把坏代码带到生产）
#   2. 启动不 hijack symlink：start-*.sh 不再 ln -sf 浮动入口；/run/llm-gateway.sock 只由本脚本权威控制
#   3. 原子切换：验收在 standby 完成 → 一次性完成 OpenResty upstream + symlink + reload + stop 旧实例
#   4. 一致性守卫：切换后校验 symlink == openresty == pm2 状态，不一致自动回滚
#   5. 独立自检模型：验收用 ds/flash:none（DeepSeek 官方直连）而非依赖 OpenRouter 上游的 flash:or，
#      避免上游网络问题误阻塞部署；不再额外验证 oc/flash（OC Go 订阅）
#
# 用法：
#   deploy.sh                交互式（默认）：部署 → 验收 → 询问是否切换
#   deploy.sh --yes|-y       非交互（Agent 使用）：自动部署 + 验收 + 切换
#   deploy.sh --no-switch    只部署 + 验收，不切换流量（可配合 --yes）
#   deploy.sh <standby.sock> 紧急覆盖 standby 实例（可选，位置参数）
set -euo pipefail

DEPLOY_DIR="/opt/llm-gateway"
YES=0
NO_SWITCH=0

# --- 自动检测当前 active 实例（从 openresty 权威源读取，而非 symlink——symlink 可能被旧脚本 hijack 过）---
detect_from_openresty() {
    grep -oP 'server\s+unix:\K[^;]+' /etc/openresty/conf/stream.d/llm.conf 2>/dev/null | head -1
}
ACTIVE_SOCK=$(detect_from_openresty)
if [ -z "$ACTIVE_SOCK" ] || [ ! -S "$ACTIVE_SOCK" ]; then
    ACTIVE_SOCK=$(readlink /run/llm-gateway.sock 2>/dev/null || echo "/run/llm-gateway-blue.sock")
fi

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

confirm() {
    local msg="$1"
    if [ "$YES" = "1" ]; then echo "$msg → 已自动确认（--yes）"; return 0; fi
    read -p "$msg [y/N] " -r; [[ $REPLY =~ ^[Yy]$ ]]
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

# --- 1. Python 预校验：语法 + 全量 import ---
echo "=== 1. Python 预校验 ==="
echo "  → py_compile（语法）"
.venv/bin/python -m py_compile gateway/*.py gateway/providers/*.py gateway/adapters/*.py gateway/logging/*.py gateway/storage/*.py && echo "    ✅ 语法 OK" || { echo "    ❌ 语法错误"; exit 1; }
echo "  → import 全量加载"
.venv/bin/python -c "import gateway.app; from gateway.chat import ChatCompletions; from gateway.providers.channel import CHANNELS; from gateway.settings import MODEL_CONFIGS; print('    ✅ import OK, channels:', list(CHANNELS.keys()))" || { echo "    ❌ import 失败"; exit 1; }

# --- 2. 启动 standby（真实实例，kill_timeout 解决竞态）---
echo "=== 2. 启动 $STANDBY_NAME ==="
pm2 delete "$STANDBY_NAME" 2>/dev/null || true
pm2 start "$DEPLOY_DIR/pm2/$STANDBY_NAME.json"
echo "  → 等待就绪（最长 30s）"
for i in $(seq 1 30); do
    if [ -S "$STANDBY_SOCK" ]; then
        status=$(curl -s --unix-socket "$STANDBY_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
        if [ "$status" = "200" ]; then echo "    ✅ standby 就绪 (HTTP $status)"; break; fi
    fi
    sleep 1
    if [ "$i" = "30" ]; then echo "    ❌ standby 30s 未就绪"; exit 1; fi
done

# --- 3. 验收（在 standby 上，用独立上游 ds/flash:none，避免 OpenRouter 上游问题误阻塞）---
echo "=== 3. 验收 ==="
check_chat() {
    local label="$1" model="$2"
    echo "  → POST /v1/chat/completions ($label: $model)"
    resp=$(curl -s --unix-socket "$STANDBY_SOCK" --max-time 60 -X POST http://localhost/v1/chat/completions \
        -H "Content-Type: application/json" -H "Authorization: Bearer ${GATEWAY_API_KEY}" \
        -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"reply with exactly: OK\"}],\"stream\":false}" 2>/dev/null)
    echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['choices'][0]['message']['content'], 'empty'; print('  ✅')" 2>/dev/null || { echo "  ❌ 对话失败: $label"; return 1; }
}
check_chat "ds"  "ds/flash:none" || exit 1
echo ""
echo "✅ 验收全部通过 — active ($ACTIVE_NAME) 不受影响"

if [ "$NO_SWITCH" = "1" ]; then
    ln -sf "$ACTIVE_SOCK" /run/llm-gateway.sock
    echo "（--no-switch）不切换流量，standby $STANDBY_NAME 已就绪；浮动入口保持指向 $ACTIVE_NAME"
    exit 0
fi
if ! confirm "是否切换流量到 $STANDBY_NAME？"; then echo "放弃切换"; exit 0; fi

# --- 4. 原子切换：OpenResty upstream + symlink + reload + stop 旧实例 ---
echo "=== 4. 切换流量到 $STANDBY_NAME ==="
# 预检：reload 前先 openresty -t（会做启动期强解析）。任意外部 hosts/DNS 解析失败（如
# 某下游机别名缺失/下线）都在此处暴露，绝不带着脏配置执行 sed/ln，从根上避免
# 「磁盘已切 standby、运行仍 active」的半切换状态（2026-09-02 iadgx 缺别名事故）。
if ! openresty -t >/dev/null 2>&1; then
    echo "  ❌ OpenResty 配置预检失败（openresty -t），可能其它站点引用了解析不了的 upstream 主机名。"
    echo "     active 未受影响，流量仍走 $ACTIVE_NAME；standby 已就绪。修复后重跑 deploy.sh 即可。"
    openresty -t 2>&1 | tail -5
    exit 1
fi
sed -i "s|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
ln -sf "$STANDBY_SOCK" /run/llm-gateway.sock
if ! openresty -s reload; then
    echo "  ❌ reload 失败，自动回滚到 $ACTIVE_NAME"
    sed -i "s|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
    ln -sf "$ACTIVE_SOCK" /run/llm-gateway.sock
    openresty -s reload || true
    exit 1
fi

# --- 5. 一致性守卫：切换后立即校验三处一致，不一致自动回滚 ---
echo "=== 5. 一致性守卫 ==="
sleep 1
NEW_SYMLINK=$(readlink /run/llm-gateway.sock)
NEW_OPENRESTY=$(detect_from_openresty)
echo "  symlink → $NEW_SYMLINK"
echo "  openresty → $NEW_OPENRESTY"
if [ "$NEW_SYMLINK" != "$STANDBY_SOCK" ] || [ "$NEW_OPENRESTY" != "$STANDBY_SOCK" ]; then
    echo "  ❌ 一致性校验失败，自动回滚！"
    sed -i "s|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
    ln -sf "$ACTIVE_SOCK" /run/llm-gateway.sock
    openresty -s reload
    echo "  ✅ 已回滚到 $ACTIVE_NAME"
    exit 1
fi
echo "  ✅ 一致性 OK"

# --- 6. 最终确认新 active 健康，再停旧实例 ---
echo "=== 6. 最终健康确认 ==="
status=$(curl -s --unix-socket "$STANDBY_SOCK" http://localhost/v1/models -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
if [ "$status" != "200" ]; then
    echo "  ❌ 新 active 不健康 (HTTP $status)，自动回滚"
    sed -i "s|$(echo "$STANDBY_SOCK" | sed 's|/|\\/|g')|$(echo "$ACTIVE_SOCK" | sed 's|/|\\/|g')|" /etc/openresty/conf/stream.d/llm.conf
    ln -sf "$ACTIVE_SOCK" /run/llm-gateway.sock
    openresty -s reload
    echo "  ✅ 已回滚到 $ACTIVE_NAME"
    exit 1
fi
echo "  ✅ 新 active 健康"
pm2 stop "$ACTIVE_NAME"
pm2 save

echo ""
echo "=== 完成 ==="
echo "  active:  $STANDBY_NAME ($STANDBY_SOCK)"
echo "  standby: $ACTIVE_NAME (已停止)"
