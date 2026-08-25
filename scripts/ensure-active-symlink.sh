#!/usr/bin/env bash
# ensure-active-symlink.sh — llm-gateway 浮动 UDS symlink 自动自愈
#
# 背景：/run/llm-gateway.sock 是 UDS 消费者（jchat/llm-cli/llm）使用的浮动入口，
#       权威控制方是 deploy.sh / rollback.sh（2026-08-19 重构，防 standby hijack）。
#       但非 deploy 流程（开机 pm2 resurrect、手动 restart、/run tmpfs 被清空）会
#       导致 symlink 缺失，下游全部断连且 pm2 list 表象正常（dump.pm2 陷阱）。
#
# 本脚本实现「active 条件自愈」：
#   - active 从 OpenResty 配置读取（权威源，与 deploy.sh 同源）
#   - 浮动 symlink 缺失或指向 ≠ active 时，原子重建为 active
#   - 幂等：standby 启动时调用也不会 hijack（只把 symlink 对齐到 OpenResty 指向的实例）
#   - OpenResty 未配置或指向的 sock 尚不存在（服务未起）时不修改，等下次检查
#
# 调用点：
#   - start-green.sh / start-blue.sh 启动后异步调用（restart/resurrect 后秒级自愈）
#   - root crontab 每分钟调用（兜底：运行中丢失 / OpenResty 晚于 PM2 启动）
set -euo pipefail

SOCK_ENTRY=/run/llm-gateway.sock
OPENRESTY_CONF=/etc/openresty/conf/stream.d/llm.conf

ACTIVE_SOCK=$(grep -oP 'server\s+unix:\K[^;]+' "$OPENRESTY_CONF" 2>/dev/null | head -1)

# OpenResty 未指向任何现存 socket（未配置 / 未启动 / 服务未就绪）→ 不动，等下次
if [ -z "$ACTIVE_SOCK" ] || [ ! -S "$ACTIVE_SOCK" ]; then
    exit 0
fi

CUR=$(readlink "$SOCK_ENTRY" 2>/dev/null || true)

if [ "$CUR" = "$ACTIVE_SOCK" ]; then
    exit 0
fi

ln -sf "$ACTIVE_SOCK" "$SOCK_ENTRY"
logger -t llm-gateway "ensure-active-symlink: $SOCK_ENTRY -> $ACTIVE_SOCK (was: ${CUR:-missing})"
