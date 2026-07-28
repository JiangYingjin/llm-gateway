"""Write usage to default.llm_usage_logs."""
from __future__ import annotations
import logging, random, threading, time
from decimal import Decimal
from datetime import datetime
from ..db import mysql_exec
from ..redis import rd
from ..settings import USD_TO_CNY_EXCHANGE_RATE

logger = logging.getLogger(__name__)
TARGET_DB = "default"

TABLE_USAGE = "llm_usage_logs"
_COLUMNS = ("model_name", "prompt_tokens", "completion_tokens", "total_tokens",
            "ttft", "elapsed_time", "tps", "cost_usd", "cost_prompt_usd",
            "cost_completion_usd", "request_id", "cache_read_tokens", "log_type", "created_at")


def _write_row(model_name, prompt_tokens, completion_tokens, ttft, elapsed_time, tps,
               cost_usd, cost_prompt_usd, cost_completion_usd, request_id, cache_read_tokens, log_type):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = (prompt_tokens or 0) + (completion_tokens or 0)
    sql = f"""INSERT INTO {TABLE_USAGE}
    (model_name, prompt_tokens, completion_tokens, total_tokens, ttft, elapsed_time, tps,
     cost_usd, cost_prompt_usd, cost_completion_usd, request_id, cache_read_tokens, log_type, created_at)
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"""
    args = (model_name, prompt_tokens, completion_tokens, total,
            Decimal(str(round(ttft, 4))) if ttft else None,
            Decimal(str(round(elapsed_time, 4))) if elapsed_time else None,
            Decimal(str(round(tps, 4))) if tps else None,
            Decimal(str(round(cost_usd, 10))) if cost_usd else None,
            Decimal(str(round(cost_prompt_usd, 10))) if cost_prompt_usd else None,
            Decimal(str(round(cost_completion_usd, 10))) if cost_completion_usd else None,
            request_id, cache_read_tokens, log_type or "", now)
    mysql_exec(sql, args)


def write_async(model_name="", prompt_tokens=0, completion_tokens=0, ttft=None, elapsed_time=None,
                tps=None, cost_usd=None, cost_prompt_usd=None, cost_completion_usd=None,
                request_id="", cache_read_tokens=0, log_type=""):
    threading.Thread(target=_write_row, args=(model_name, prompt_tokens, completion_tokens, ttft,
                                               elapsed_time, tps, cost_usd, cost_prompt_usd,
                                               cost_completion_usd, request_id, cache_read_tokens, log_type),
                     daemon=False).start()


def gen_request_id() -> str:
    ts = datetime.now().strftime("%Y%m%d%H%M%S%f")
    rn = random.randint(1000, 9999)
    return f"{ts}{rn}"
