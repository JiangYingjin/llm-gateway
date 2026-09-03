"""叶子模型故障切换通知（PROP-030 增强）：切换到备用上游时异步通知用户。"""

from __future__ import annotations

import json
import logging
import threading
import urllib.request

logger = logging.getLogger(__name__)

NOTIFY_URL = "http://192.168.20.24:8001/notify"


def notify_failover(model: str, from_uid: str, to_uid: str, reason: str) -> None:
    """异步通知：叶子 from_uid 故障，model 已自动切换到 to_uid。"""
    def _send() -> None:
        content = f"LLM 网关 {model} 叶子故障自动切换：{from_uid} → {to_uid}（{reason[:500]}）"
        data = json.dumps({"title": "LLM 叶子模型故障切换", "content": content}, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(NOTIFY_URL, data=data,
                                         headers={"Content-Type": "application/json; charset=utf-8"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                logger.info("failover notify ok (%s)", resp.status)
        except Exception as e:  # noqa: BLE001
            logger.warning("failover notify failed: %s", e)

    threading.Thread(target=_send, daemon=True).start()


def notify_all_down(model: str, candidates: list, reason: str) -> None:
    """所有候选叶子均不可用，通知用户。"""
    def _send() -> None:
        content = f"LLM 网关 {model} 所有候选叶子均不可用 {candidates}（{reason[:500]}）"
        data = json.dumps({"title": "LLM 候选叶子全部不可用", "content": content}, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(NOTIFY_URL, data=data,
                                         headers={"Content-Type": "application/json; charset=utf-8"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                logger.info("all-down notify ok (%s)", resp.status)
        except Exception as e:  # noqa: BLE001
            logger.warning("all-down notify failed: %s", e)

    threading.Thread(target=_send, daemon=True).start()
