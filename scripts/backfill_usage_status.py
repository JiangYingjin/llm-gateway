"""回填 llm_usage_logs.status，并核对 MongoDB 请求状态。

用法：cd ~/proj/llm-gateway && python3 scripts/backfill_usage_status.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from gateway.db import mongo_db, mysql_exec

TABLE = "llm_usage_logs"
BATCH_SIZE = 500


def main() -> None:
    mongo = mongo_db("default")["chat_completion_logs"]
    docs = mongo.find(
        {"status": {"$in": ["ok", "error"]}, "request_id": {"$exists": True, "$ne": ""}},
        {"request_id": 1, "status": 1, "_id": 0},
    )
    ids_by_status = {"ok": set(), "error": set()}
    for row in docs:
        request_id = row.get("request_id")
        status = row.get("status")
        if request_id and status in ids_by_status:
            ids_by_status[status].add(request_id)

    matched_by_status = {"ok": 0, "error": 0}
    for status, request_ids in ids_by_status.items():
        ids = list(request_ids)
        for start in range(0, len(ids), BATCH_SIZE):
            batch = ids[start : start + BATCH_SIZE]
            placeholders = ",".join(["%s"] * len(batch))
            rows = mysql_exec(
                f"SELECT request_id FROM {TABLE} WHERE request_id IN ({placeholders})",
                tuple(batch),
            ) or []
            matched_by_status[status] += len({row["request_id"] for row in rows})
            mysql_exec(
                f"UPDATE {TABLE} SET status=%s WHERE request_id IN ({placeholders})",
                (status, *batch),
            )

    counts = mysql_exec(
        f"SELECT status, COUNT(*) n FROM {TABLE} GROUP BY status ORDER BY status"
    ) or []
    print(f"Mongo ok with request_id: {len(ids_by_status['ok'])}")
    print(f"Mongo error with request_id: {len(ids_by_status['error'])}")
    print(f"MySQL matched ok request_id: {matched_by_status['ok']}")
    print(f"MySQL matched error request_id: {matched_by_status['error']}")
    print(f"MySQL status counts: {counts}")


if __name__ == "__main__":
    main()
