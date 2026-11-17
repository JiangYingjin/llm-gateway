"""共享 httpx.AsyncClient 连接池（按 proxy 分组）。

原生异步下，每请求新建 httpx.AsyncClient 会重复 TCP/TLS 建连、无 keep-alive
复用（非流式/顺序请求开销明显，高并发下形成连接风暴 + TIME_WAIT 堆积）。
本模块提供按 proxy 分组的共享连接池：同组复用连接，lifespan shutdown 统一关闭。

分组键 = proxy 值（None=直连 / CLASH_PROXY_URL / 具体节点）——httpx 连接池按
client 隔离，不同代理绝不能串用连接，故按 proxy 各建一个 client。

超时走 per-request（httpx 支持 send/get 的 timeout 参数）：共享 client 只设
通用默认，各通道按需覆盖（gemini read 300s、图片下载 15s、主请求 900s）。
"""

import logging
from typing import Optional

import httpx

from .settings import CLASH_PROXY_URL  # noqa: F401  # 供调用方引用统一代理常量

logger = logging.getLogger(__name__)

# 连接池上限：max_connections 控制并发连接（超限排队），
# max_keepalive 控制空闲 keep-alive 连接保留数（防空闲连接占 FD）。
# keepalive_expiry 从 httpx 默认 5s 提到 300s（2026-11-17）：对话场景两轮间隔
# 常超过 5s，默认值会让每个新轮次重新 TCP+TLS 握手（实测冷连接多 55ms TLS +
# 一次 Cloudflare 边缘冷路径，约 100ms/TTFB）；300s 覆盖正常思考间隔，
# 上限由 max_keepalive_connections=100 兜住，不会无限堆积。
DEFAULT_LIMITS = httpx.Limits(
    max_connections=500, max_keepalive_connections=100, keepalive_expiry=300.0,
)
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)

# HTTP/2 开关（分通道，2026-08-21 生产实测）：
# - 直连通道（proxy=None）开 h2：多路复用 1 条连接承载 64+ 并发流（连接数 64→1），
#   64 并发 lite:or p50 -23%、直连 128 并发稳定 → 明确收益。
# - 代理通道（走 mihomo，proxy=CLASH_PROXY_URL）**高并发(128)开 h2 显著变差**
#   （p50 2.66→6.52s，mihomo 对 h2 隧道高并发流调度瓶颈）→ 保持 h1。
HTTP2_DIRECT = True
HTTP2_PROXY = False

_clients: dict[tuple, httpx.AsyncClient] = {}


def _key(proxy: Optional[str], http2: bool) -> tuple:
    # 分组键含 http2 维度：httpx 的 http2 是 client 级设置，h1/h2 不能共用连接池
    return (proxy if proxy is not None else "__direct__", "2" if http2 else "1")


def get_client(proxy: Optional[str] = None, *, limits: Optional[httpx.Limits] = None,
               http2: Optional[bool] = None) -> httpx.AsyncClient:
    """获取（懒建）指定 proxy 分组的共享 AsyncClient。

    proxy 分组 + http1/http2 分池（httpx client 级设置不可混用连接）。
    http2 默认按通道策略：直连开 h2 / 代理走 mihomo 保持 h1（实测见模块注释）。
    asyncio 单线程内 dict 读写天然安全；已关闭的 client 自动重建。
    超时请用 per-request 传入（如 send(request, timeout=...) / get(url, timeout=...)）。
    """
    if http2 is None:
        http2 = HTTP2_DIRECT if proxy in (None, "") else HTTP2_PROXY
    key = _key(proxy, http2)
    c = _clients.get(key)
    if c is None or c.is_closed:
        c = httpx.AsyncClient(proxy=proxy, timeout=DEFAULT_TIMEOUT,
                              limits=limits or DEFAULT_LIMITS, trust_env=False, http2=http2)
        _clients[key] = c
        logger.info("共享连接池初始化: proxy=%s http2=%s", key[0], key[1])
    return c


def pool_stats() -> dict:
    """连接池状态（评估/排障用）：分组数 + 每组的连接数。"""
    out = {}
    for key, c in _clients.items():
        try:
            conns = len(c._transport._pool._connections)  # 内部结构，尽力而为
        except Exception:  # noqa: BLE001
            conns = -1
        out[key] = conns
    return out


async def close_all() -> None:
    """关闭所有共享连接池（lifespan shutdown 调用）。"""
    for key, c in _clients.items():
        try:
            await c.aclose()
            logger.info("共享连接池关闭: %s", key)
        except Exception as e:  # noqa: BLE001
            logger.warning("关闭连接池 %s 失败: %s", key, e)
    _clients.clear()
