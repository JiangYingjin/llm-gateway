"""叶子模型故障切换通知（PROP-030 增强）：切换到备用上游时异步通知用户。"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import urllib.request

logger = logging.getLogger(__name__)

NOTIFY_UDS = os.environ.get("DJ_NOTIFY_UDS", "/run/dj_main.sock")
NOTIFY_URL = os.environ.get("DJ_NOTIFY_URL", "https://dj.int.jyj.cx/notify")


def _post_uds(data: bytes) -> int:
    request = (
        b"POST /notify HTTP/1.1\r\n"
        b"Host: dj.jyj.cx\r\n"
        b"Content-Type: application/json; charset=utf-8\r\n"
        b"Content-Length: " + str(len(data)).encode("ascii") + b"\r\n"
        b"Connection: close\r\n\r\n"
        + data
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(10)
        sock.connect(NOTIFY_UDS)
        sock.sendall(request)
        raw = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            raw += chunk
    return int(raw.split(b"\r\n", 1)[0].split()[1])


def _post_notify(data: bytes) -> int:
    if os.path.exists(NOTIFY_UDS):
        return _post_uds(data)
    req = urllib.request.Request(
        NOTIFY_URL,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status


def notify_failover(model: str, from_uid: str, to_uid: str, reason: str) -> None:
    """异步通知：叶子 from_uid 故障，model 已自动切换到 to_uid。"""
    def _send() -> None:
        content = f"LLM 网关 {model} 叶子故障自动切换：{from_uid} → {to_uid}（{reason[:500]}）"
        data = json.dumps({"title": "LLM 叶子模型故障切换", "content": content}, ensure_ascii=False).encode("utf-8")
        try:
            logger.info("failover notify ok (%s)", _post_notify(data))
        except Exception as e:  # noqa: BLE001
            logger.warning("failover notify failed: %s", e)

    threading.Thread(target=_send, daemon=True).start()


def notify_all_down(model: str, candidates: list, reason: str) -> None:
    """所有候选叶子均不可用，通知用户。"""
    def _send() -> None:
        content = f"LLM 网关 {model} 所有候选叶子均不可用 {candidates}（{reason[:500]}）"
        data = json.dumps({"title": "LLM 候选叶子全部不可用", "content": content}, ensure_ascii=False).encode("utf-8")
        try:
            logger.info("all-down notify ok (%s)", _post_notify(data))
        except Exception as e:  # noqa: BLE001
            logger.warning("all-down notify failed: %s", e)

    threading.Thread(target=_send, daemon=True).start()
