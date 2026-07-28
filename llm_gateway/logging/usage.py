"""Write usage to default.llm_usage_logs (with cost columns)."""

from __future__ import annotations

import logging
import random
import threading
import time
from decimal import Decimal
from datetime import datetime

from lib.db import get_mysql_executer
from .._redis import rd

from ..config import USD_TO_CNY_EXCHANGE_RATE

logger = logging.getLogger(__name__)

TARGET_DB = "default"
# Canonical API type (OpenAI-style): chat_completion | embedding | image_generation
# 实际 log_type 由调用者通过 log_type 参数覆盖
LOG_TYPE = "chat_completion"


def gen_request_id() -> str:
    """One-api style: YYYYMMDDHHmmss + 8 random digits，便于从 ID 看出请求时间。"""
    return datetime.now().strftime("%Y%m%d%H%M%S") + "".join(
        random.choices("0123456789", k=8)
    )


def get_usd_cny_rate() -> float:
    """Redis 汇率，无则用 config 默认值。"""
    raw = rd.get("ExchangeRate.USD/CNY")
    return float(raw) if raw else USD_TO_CNY_EXCHANGE_RATE


def write(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft: float,
    elapsed_time: float,
    tps: float | None,
    cost_usd: float,
    cost_prompt_usd: float,
    cost_completion_usd: float,
    request_id: str = "",
    *,
    cache_read_tokens: int = 0,
    log_type: str = "",
) -> None:
    """写入一条 llm_usage_logs 记录。cost 均为人民币（CNY）；ttft 单位秒。
    tps 在 gen_time 过小时为 NULL，避免单条虚高；报表建议用 sum(completion_tokens)/sum(elapsed_time-ttft)。
    cache_read_tokens 为 prompt 中来自缓存的 token 数，缺省 0（与提案 usage-token-fields 一致）。"""
    created_at = int(time.time())
    rate = get_usd_cny_rate()
    cost = float(Decimal(str(cost_usd)) * Decimal(str(rate)))
    cost_prompt = float(Decimal(str(cost_prompt_usd)) * Decimal(str(rate)))
    cost_completion = float(Decimal(str(cost_completion_usd)) * Decimal(str(rate)))

    _log_type = log_type or LOG_TYPE
    mysql = get_mysql_executer(TARGET_DB)
    mysql(
        "INSERT INTO llm_usage_logs "
        "(request_id, created_at, type, model_name, prompt_tokens, completion_tokens, "
        "ttft, elapsed_time, tps, cost_prompt, cost_completion, cost, cache_read_tokens) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            (request_id or "")[:191],
            created_at,
            _log_type,
            (model_name or "")[:191],
            prompt_tokens,
            completion_tokens,
            round(ttft, 3),
            elapsed_time,
            round(tps, 3) if tps is not None else None,
            cost_prompt,
            cost_completion,
            cost,
            cache_read_tokens,
        ),
    )


def write_async(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    ttft: float,
    elapsed_time: float,
    tps: float | None,
    cost_usd: float,
    cost_prompt_usd: float,
    cost_completion_usd: float,
    request_id: str = "",
    *,
    cache_read_tokens: int = 0,
    log_type: str = "",
) -> None:
    """异步写入一条 llm_usage_logs 记录：在后台线程中执行 write()，不阻塞调用方。
    进程崩溃时可能丢该条记录，与 Mongo 异步写同理。"""
    def _run() -> None:
        try:
            write(
                model_name=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft=ttft,
                elapsed_time=elapsed_time,
                tps=tps,
                cost_usd=cost_usd,
                cost_prompt_usd=cost_prompt_usd,
                cost_completion_usd=cost_completion_usd,
                request_id=request_id,
                cache_read_tokens=cache_read_tokens,
                log_type=log_type,
            )
        except Exception as e:
            logger.warning(
                "usage_log.write_async failed: %s", e, exc_info=True
            )

    threading.Thread(target=_run, daemon=True).start()
