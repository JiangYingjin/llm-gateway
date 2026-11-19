"""Write usage to default.llm_usage_logs (MySQL)."""
from __future__ import annotations
import logging, random, threading, time
from decimal import Decimal
from ..db import mysql_exec
from ..redis import rd
from ..settings import USD_TO_CNY_EXCHANGE_RATE

logger = logging.getLogger(__name__)
TABLE = "llm_usage_logs"


def _get_rate() -> float:
    try:
        return float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
    except Exception:
        return USD_TO_CNY_EXCHANGE_RATE


def _to_decimal(value, precision=8) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(round(value, precision)))


def _write_row(model_name, prompt_tokens, completion_tokens, ttft, elapsed_time, tps,
               cost_usd, cost_prompt_usd, cost_completion_usd, request_id, cache_read_tokens, log_type,
               leaf_model="", status="ok", upstream_provider="", route_reason=""):
    now = int(time.time())
    rate = _get_rate()
    cp = _to_decimal((cost_prompt_usd or 0) * rate)
    cc = _to_decimal((cost_completion_usd or 0) * rate)
    ct = _to_decimal((cost_usd or 0) * rate)
    sql = f"""INSERT INTO {TABLE}
     (model_name, prompt_tokens, completion_tokens, ttft, elapsed_time, tps,
      cost_prompt, cost_completion, cost, request_id, cache_read_tokens, type, status, created_at, leaf_model,
      upstream_provider, route_reason)
     VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"""

    args = (model_name, prompt_tokens, completion_tokens,
            _to_decimal(ttft, 3), _to_decimal(elapsed_time, 3), _to_decimal(tps, 3),
            cp, cc, ct, request_id, cache_read_tokens, log_type or None, status or "ok", now,
            leaf_model or None, upstream_provider or None, route_reason or None)
    mysql_exec(sql, args)


def write_async(model_name="", prompt_tokens=0, completion_tokens=0, ttft=None, elapsed_time=None,
                tps=None, cost_usd=None, cost_prompt_usd=None, cost_completion_usd=None,
                request_id="", cache_read_tokens=0, log_type="", leaf_model="", status="ok",
                upstream_provider="", route_reason=""):
    threading.Thread(target=_write_row, args=(model_name, prompt_tokens, completion_tokens, ttft,
                                               elapsed_time, tps, cost_usd, cost_prompt_usd,
                                               cost_completion_usd, request_id, cache_read_tokens, log_type,
                                               leaf_model, status, upstream_provider, route_reason),
                     daemon=True).start()


def gen_request_id() -> str:
    ts = time.strftime("%Y%m%d%H%M%S", time.localtime())
    rn = random.randint(10000000, 99999999)
    return f"{ts}{rn}"
