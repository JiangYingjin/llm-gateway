"""回填 MongoDB chat_completion_logs.leaf_model（Django 日志页读此字段）。

背景：llm_usage_logs(MySQL) 已回填 leaf_model，但 chat_completion_logs(Mongo) 漏了——
网关 2026-08-20 23:29 起才写 mongo.leaf_model，此前约 11 万文档无此字段，
而 Django /logs/chat_completion/ 的「叶子模型」列读的是 Mongo 的 leaf_model → 页面大量显示空。

Mongo 文档无 upstream_id（那是 MySQL 字段），可用字段：model（初始名）+ preset（MODEL_CONFIGS key）。

推断规则（保守，不臆造，按优先级）：
1. preset 为 MODEL_CONFIGS 内联叶子（无 upstreams）→ 用 preset（如 oc/flash→preset=oc/dsv4f）
2. preset 形如 "<X>:or" 且 X 为内联叶子 → 用 X（旧 OpenRouter 变体，如 lite:or，但 X=lite 是叶子）
3. model 或 preset 经 resolve_alias 后为内联叶子 → 用
4. 其余历史路由名（jyj.cx/lite、kilo 等无 preset 或解析不到）→ 保持缺省，不臆造

用法：cd ~/proj/llm-gateway && python3 scripts/backfill_leaf_model_mongo.py [--dry] [--limit N]
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from gateway.settings import MODEL_CONFIGS, resolve_alias  # noqa: E402
from gateway.db import mongo_db  # noqa: E402

_MONGO_DB = "default"
_MONGO_COL = "chat_completion_logs"


def leaf_from_preset_model(preset: str, model: str) -> str | None:
    """从 preset/model 推断叶子；无法确定返回 None。"""
    candidates = [preset, model]
    # 1. 直接是内联叶子
    for c in candidates:
        if not c:
            continue
        cfg = MODEL_CONFIGS.get(c)
        if cfg and "candidates" not in cfg:
            return c
    # 2. :or 后缀，前段是内联叶子
    for c in candidates:
        if c and c.endswith(":or"):
            base = c[:-3]
            cfg = MODEL_CONFIGS.get(base)
            if cfg and "candidates" not in cfg:
                return base
    # 3. resolve_alias 后是内联叶子
    for c in candidates:
        r = resolve_alias(c or "")
        if r and r != c:
            cfg = MODEL_CONFIGS.get(r)
            if cfg and "candidates" not in cfg:
                return r
    return None


def main() -> None:
    dry = "--dry" in sys.argv
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    db = mongo_db(_MONGO_DB)
    col = db[_MONGO_COL]
    q = {"leaf_model": {"$exists": False}}
    total = col.count_documents(q)
    print(f"Mongo 缺 leaf_model: {total} 条 ({'DRY-RUN' if dry else '实际写入'})")
    # 批量：先按推断的叶子分组，再逐组 update_many（避免几十万次单条 update）
    groups: dict[str, list] = {}   # leaf -> [_id 列表]
    skipped = 0
    cursor = col.find(q, {"_id": 1, "model": 1, "preset": 1})
    if limit:
        from itertools import islice
        cursor = islice(cursor, limit)
    for doc in cursor:
        leaf = leaf_from_preset_model(doc.get("preset") or "", doc.get("model") or "")
        if not leaf:
            skipped += 1
            continue
        groups.setdefault(leaf, []).append(doc["_id"])
    updated = sum(len(v) for v in groups.values())
    if dry:
        print(f"DRY-RUN: 可分 {len(groups)} 组、可回填 {updated}，跳过 {skipped}")
        for leaf, ids in list(groups.items())[:15]:
            print(f"  {leaf}: {len(ids)} 条")
    else:
        for leaf, ids in groups.items():
            col.update_many({"_id": {"$in": ids}}, {"$set": {"leaf_model": leaf}})
        print(f"完成: 分组批量回填 {updated} 条（{len(groups)} 组），跳过 {skipped}")


if __name__ == "__main__":
    main()
