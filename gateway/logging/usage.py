"""Write usage to default.llm_usage_logs (MySQL)."""
from __future__ import annotations
import logging, random, threading, time
from decimal import Decimal
from ..db import mysql_exec
from ..settings import USD_TO_CNY_EXCHANGE_RATE

logger = logging.getLogger(__name__)
TABLE = "llm_usage_logs"


def _write_row(model_name, prompt_tokens, completion_tokens, ttft, elapsed_time, tps,
               cost_usd, cost_prompt_usd, cost_completion_usd, request_id, cache_read_tokens):
    now = int(time.time())
    sql = f"""INSERT INTO {TABLE}
    (model_name, prompt_tokens, completion_tokens, ttft, elapsed_time, tps,
     cost_prompt, cost_completion, cost, request_id, cache_read_tokens, created_at)
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"""
    cost_prompt = Decimal(str(round(cost_prompt_usd * USD_TO_CNY_EXCHANGE_RATE, 8))) if cost_prompt_usd else Decimal("0")
    cost_comp = Decimal(str(round(cost_completion_usd * USD_TO_CNY_EXCHANGE_RATE, 8))) if cost_completion_usd else Decimal("0")
    cost_total = Decimal(str(round(cost_usd * USD_TO_CNY_EXCHANGE_RATE, 8))) if cost_usd else Decimal("0")
    args = (model_name, prompt_tokens, completion_tokens,
            Decimal(str(round(ttft, 3))) if ttft else None,
            Decimal(str(round(elapsed_time, 3))) if elapsed_time else None,
            Decimal(str(round(tps, 3))) if tps else None,
            cost_prompt, cost_comp, cost_total,
            request_id, cache_read_tokens, now)
    mysql_exec(sql, args)


def write_async(model_name="", prompt_tokens=0, completion_tokens=0, ttft=None, elapsed_time=None,
                tps=None, cost_usd=None, cost_prompt_usd=None, cost_completion_usd=None,
                request_id="", cache_read_tokens=0, log_type=""):
    threading.Thread(target=_write_row, args=(model_name, prompt_tokens, completion_tokens, ttft,
                                               elapsed_time, tps, cost_usd, cost_prompt_usd,
                                               cost_completion_usd, request_id, cache_read_tokens),
                     daemon=True).start()


def gen_request_id() -> str:
    ts = time.strftime("%Y%m%d%H%M%S", time.localtime())
    rn = random.randint(10000000, 99999999)
    return f"{ts}{rn}"
