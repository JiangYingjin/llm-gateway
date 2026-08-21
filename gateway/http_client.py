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
# max_keepalive 控制空闲 keep-alive 连接保留数（防空闲连接占 FD）
DEFAULT_LIMITS = httpx.Limits(max_connections=500, max_keepalive_connections=100)
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=10.0, pool=10.0)

_clients: dict[str, httpx.AsyncClient] = {}


def _key(proxy: Optional[str]) -> str:
    return proxy if proxy is not None else "__direct__"


def get_client(proxy: Optional[str] = None, *, limits: Optional[httpx.Limits] = None,
               http2: bool = False) -> httpx.AsyncClient:
    """获取（懒建）指定 proxy 分组的共享 AsyncClient。

    asyncio 单线程内 dict 读写天然安全；已关闭的 client 自动重建。
    超时请用 per-request 传入（如 send(request, timeout=...) / get(url, timeout=...)）。
    """
    key = _key(proxy)
    c = _clients.get(key)
    if c is None or c.is_closed:
        c = httpx.AsyncClient(proxy=proxy, timeout=DEFAULT_TIMEOUT,
                              limits=limits or DEFAULT_LIMITS, trust_env=False, http2=http2)
        _clients[key] = c
        logger.info("共享连接池初始化: proxy=%s (http2=%s)", key, http2)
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
