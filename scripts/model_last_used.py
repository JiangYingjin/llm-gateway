#!/usr/bin/env python3
"""列出网关每个已配置模型的最后使用时间，并保留别名/候选链证据。

同时读取 MongoDB 完整请求日志和 MySQL 用量日志。每行的 last_requested 是该名称
实际出现在请求 model 字段中的最后时间；last_routed 是该入口实际路由到其静态
候选链叶子的最后时间。别名不会继承目标模型的请求日期，避免把目标的调用误报成
别名本身被调用。静态链仅用于解释可达叶子，实时使用证据来自数据库日志。

用法：python3 scripts/model_last_used.py [--format table|csv|json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from gateway.db import mongo_db, mysql_exec
from gateway.settings import MODEL_ALIASES, MODEL_CONFIGS, resolve_alias

TZ = ZoneInfo("Asia/Shanghai")


def _epoch(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value):
    stamp = _epoch(value)
    return datetime.fromtimestamp(stamp, TZ).strftime("%Y-%m-%d %H:%M:%S") if stamp else ""


def _collect_mongo():
    """从完整请求日志按入口模型和最终叶子汇总；不读取 prompt/response 内容。"""
    pipeline = [
        {"$group": {
            "_id": {"model": "$model", "leaf": "$leaf_model", "status": "$status",
                    "requested_protocol": "$requested_protocol", "leaf_protocol": "$leaf_protocol",
                    "conversion_mode": "$conversion_mode"},
            "last": {"$max": "$created_at"}, "count": {"$sum": 1},
        }},
    ]
    return list(mongo_db("default")["chat_completion_logs"].aggregate(pipeline, allowDiskUse=True))


def _collect_mysql():
    sql = """SELECT model_name, leaf_model, status, MAX(created_at) AS last_at, COUNT(*) AS n
             FROM llm_usage_logs GROUP BY model_name, leaf_model, status"""
    return mysql_exec(sql) or []


def _reachable_leaves(name: str) -> tuple[list[str], list[str]]:
    """走完整 alias/candidates 链；有环时终止，并返回叶子与链路节点。"""
    leaves: set[str] = set()
    nodes: list[str] = []
    visiting: set[str] = set()

    def visit(key: str):
        if key in visiting:
            return
        visiting.add(key)
        if key not in nodes:
            nodes.append(key)
        target = MODEL_ALIASES.get(key)
        if target:
            visit(target)
            return
        cfg = MODEL_CONFIGS.get(key) or {}
        candidates = cfg.get("candidates") or []
        if candidates:
            for child in candidates:
                visit(child)
        elif key in MODEL_CONFIGS:
            leaves.add(key)

    visit(name)
    return sorted(leaves), nodes


def build_report(mongo_rows, mysql_rows):
    # Per-model request timeline. Mongo captures successes and failures; MySQL extends
    # older usage history. Max timestamps are safe to merge; counts are kept per source.
    requested: dict[str, dict] = {}
    routed: dict[tuple[str, str], dict] = {}
    protocol_stats: dict[tuple[str, str, str, str, str, str], int] = {}
    observed_names: set[str] = set()

    def add(model, leaf, status, stamp, source, requested_protocol="", leaf_protocol="", conversion=""):
        if not model:
            return
        model = str(model)
        leaf = str(leaf or "")
        observed_names.add(model)
        if leaf:
            observed_names.add(leaf)
        rec = requested.setdefault(model, {"last": None, "ok": None, "error": None, "mongo": 0, "mysql": 0})
        rec[source] += 1
        ts = _epoch(stamp)
        if ts is not None:
            rec["last"] = max(rec["last"] or ts, ts)
            if status in ("ok", "success", "succeeded"):
                rec["ok"] = max(rec["ok"] or ts, ts)
            elif status and status not in ("ok", "success", "succeeded"):
                rec["error"] = max(rec["error"] or ts, ts)
        if leaf:
            pair = routed.setdefault((model, leaf), {"last": None, "ok": None, "mongo": 0, "mysql": 0})
            pair[source] += 1
            if ts is not None:
                pair["last"] = max(pair["last"] or ts, ts)
                if status in ("ok", "success", "succeeded"):
                    pair["ok"] = max(pair["ok"] or ts, ts)
        if source == "mongo" and requested_protocol and leaf_protocol:
            if requested_protocol != leaf_protocol or (conversion and conversion != "native"):
                key = (model, leaf, requested_protocol, leaf_protocol, conversion or "unknown", str(status or "unknown"))
                protocol_stats[key] = protocol_stats.get(key, 0) + 1

    for row in mongo_rows:
        key = row.get("_id") or {}
        add(key.get("model"), key.get("leaf"), key.get("status"), row.get("last"), "mongo",
            key.get("requested_protocol"), key.get("leaf_protocol"), key.get("conversion_mode"))
    for row in mysql_rows:
        add(row.get("model_name"), row.get("leaf_model"), row.get("status"), row.get("last_at"), "mysql")

    names = set(MODEL_CONFIGS) | set(MODEL_ALIASES) | observed_names
    report = []
    for name in sorted(names):
        leaves, nodes = _reachable_leaves(name)
        own = requested.get(name, {})
        routed_rows = [routed[(name, leaf)] for leaf in leaves if (name, leaf) in routed]
        last_routed = max((r["last"] for r in routed_rows if r["last"] is not None), default=None)
        last_routed_ok = max((r["ok"] for r in routed_rows if r["ok"] is not None), default=None)
        # 这是静态链所有可达物理叶子的全局活跃度，不表示请求一定由当前入口发起。
        descendant_rows = [rec for (entry, leaf), rec in routed.items() if leaf in leaves]
        last_descendant = max((r["last"] for r in descendant_rows if r["last"] is not None), default=None)
        last_descendant_ok = max((r["ok"] for r in descendant_rows if r["ok"] is not None), default=None)
        category = "配置" if name in MODEL_CONFIGS else "别名" if name in MODEL_ALIASES else "仅日志"
        report.append({
            "model": name,
            "kind": category,
            "last_requested": _fmt(own.get("last")),
            "last_success": _fmt(own.get("ok")),
            "last_error": _fmt(own.get("error")),
            "last_routed_in_chain": _fmt(last_routed),
            "last_success_in_chain": _fmt(last_routed_ok),
            "last_descendant_leaf_seen_global": _fmt(last_descendant),
            "last_descendant_leaf_success_global": _fmt(last_descendant_ok),
            "mongo_rows": own.get("mongo", 0),
            "mysql_rows": own.get("mysql", 0),
            "alias_target": resolve_alias(name) if name in MODEL_ALIASES else "",
            "chain": " -> ".join(nodes),
            "reachable_leaves": ",".join(leaves),
        })
    anomalies = [
        {"model": k[0], "leaf_model": k[1], "requested_protocol": k[2], "leaf_protocol": k[3],
         "conversion_mode": k[4], "status": k[5], "count": n}
        for k, n in sorted(protocol_stats.items(), key=lambda item: (-item[1], item[0]))
    ]
    return report, anomalies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    args = parser.parse_args()
    mongo_rows = _collect_mongo()
    mysql_rows = _collect_mysql()
    report, anomalies = build_report(mongo_rows, mysql_rows)
    if args.format == "json":
        print(json.dumps({"timezone": "Asia/Shanghai", "models": report,
                          "protocol_anomalies": anomalies}, ensure_ascii=False, indent=2))
    elif args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=list(report[0]) if report else [])
        writer.writeheader()
        writer.writerows(report)
    else:
        headers = ("模型", "类型", "最后请求", "最后成功", "最后失败", "该入口最后命中链路", "该入口链路最后成功",
                   "后代叶子全局最后出现", "可达叶子")
        print("\t".join(headers))
        for row in report:
            print("\t".join((row["model"], row["kind"], row["last_requested"], row["last_success"],
                             row["last_error"], row["last_routed_in_chain"],
                             row["last_success_in_chain"], row["last_descendant_leaf_seen_global"],
                             row["reachable_leaves"])))
        print("\n协议转换/协议不匹配（Mongo 请求日志）")
        if not anomalies:
            print("无")
        for row in anomalies:
            print("\t".join(str(row[k]) for k in ("model", "leaf_model", "requested_protocol", "leaf_protocol", "conversion_mode", "status", "count")))
    print(f"\n数据源：Mongo 聚合组 {len(mongo_rows)}；MySQL 聚合组 {len(mysql_rows)}；模型名 {len(report)}。", file=sys.stderr)


if __name__ == "__main__":
    main()
