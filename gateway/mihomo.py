"""mihomo (Clash Meta) API 封装 — 切换代理节点"""

import json
import logging
import random
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

CONTROLLER = "http://127.0.0.1:30002"
SECRET = "mihomo"
GROUP = "SG"


def _req(path: str, method: str = "GET", data: dict | None = None, timeout: int = 10) -> dict:
    url = f"{CONTROLLER.rstrip('/')}{path}"
    headers = {"Authorization": f"Bearer {SECRET}"}
    if data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
    else:
        req = urllib.request.Request(url, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw.strip() else {}


def get_group_nodes() -> tuple[str | None, list[str]]:
    out = _req("/proxies")
    proxies = out.get("proxies") or out
    if GROUP not in proxies:
        raise ValueError(f"未找到策略组: {GROUP}")
    info = proxies[GROUP]
    all_nodes = info.get("all") or []
    if not all_nodes:
        raise ValueError(f"组 {GROUP} 无可用节点")
    return info.get("now"), all_nodes


def rotate_sg_random() -> str:
    now, all_nodes = get_group_nodes()
    others = [n for n in all_nodes if n != now]
    if not others:
        return now or all_nodes[0]
    choice = random.choice(others)
    _req(f"/proxies/{GROUP}", "PUT", {"name": choice})
    logger.info("mihomo 已切换到代理节点: %s", choice)
    return choice
