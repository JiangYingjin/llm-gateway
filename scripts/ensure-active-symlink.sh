#!/usr/bin/env bash
# ensure-active-symlink.sh — 服务就绪后对齐浮动 UDS symlink（生命周期钩子式，非轮询）
#
# 背景：/run/llm-gateway.sock 是 UDS 消费者（jchat/llm-cli/llm）使用的浮动入口，
#       权威控制方是 deploy.sh / rollback.sh（2026-08-19 重构，防 standby hijack）。
#       但非 deploy 流程（开机 pm2 resurrect、手动 restart、/run tmpfs 重启清空）会
#       导致 symlink 缺失，下游全部断连且 pm2 list 表象正常（dump.pm2 陷阱）。
#
# 本脚本实现「active 条件自愈」，由 start-*.sh 启动后异步调用一次：
#   - 等待本实例 sock 就绪（uvicorn 已建 socket）
#   - 等待 OpenResty 指向确定且 sock 存在（覆盖开机时序：OpenResty 晚于 PM2 启动）
#   - 浮动 symlink 缺失或指向 ≠ active 时，原子重建为 active（OpenResty 权威源）
#   - 幂等：standby 启动时调用也不会 hijack（只把 symlink 对齐到 OpenResty 指向的实例）
#   - 超时仍不可用则静默退出（本次放弃；下一次服务启动会再挂钩）
#
# 用法：ensure-active-symlink.sh [本实例sock]   # 如 /run/llm-gateway-green.sock
set -euo pipefail

SOCK_ENTRY=/run/llm-gateway.sock
OPENRESTY_CONF=/etc/openresty/conf/stream.d/llm.conf
SELF_SOCK="${1:-}"

# 1. 等待本实例 sock 就绪（最多 30s）
if [ -n "$SELF_SOCK" ]; then
    for _ in $(seq 1 60); do
        [ -S "$SELF_SOCK" ] && break
        sleep 0.5
    done
fi

# 2. 等待 OpenResty 指向确定且 sock 存在（最多 30s）
ACTIVE_SOCK=""
for _ in $(seq 1 60); do
    ACTIVE_SOCK=$(grep -oP 'server\s+unix:\K[^;]+' "$OPENRESTY_CONF" 2>/dev/null | head -1)
    [ -n "$ACTIVE_SOCK" ] && [ -S "$ACTIVE_SOCK" ] && break
    ACTIVE_SOCK=""
    sleep 0.5
done

# 仍不可用（OpenResty 未配置 / 服务未起）→ 本次放弃，等下一次服务启动
if [ -z "$ACTIVE_SOCK" ]; then
    exit 0
fi

# 3. 对齐浮动入口
CUR=$(readlink "$SOCK_ENTRY" 2>/dev/null || true)
if [ "$CUR" = "$ACTIVE_SOCK" ]; then
    exit 0
fi

ln -sf "$ACTIVE_SOCK" "$SOCK_ENTRY"
logger -t llm-gateway "ensure-active-symlink: $SOCK_ENTRY -> $ACTIVE_SOCK (was: ${CUR:-missing})"
