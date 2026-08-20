"""回填 llm_usage_logs.leaf_model 与 MongoDB chat_completion_logs.leaf_model。

策略（保守，只精确回填能确定者，不臆造）：
1. 有 upstream_id → 用 UPSTREAM_TO_LEAF 精确映射
2. 无 upstream_id 但 model_name 本身就是当前内联叶子（MODEL_CONFIGS 无 upstreams）→ 填自身
3. 无 upstream_id 但 model_name 是别名（resolve_alias 后是叶子）→ 填 resolve_alias 结果
4. 其余（一切皆模型之前的历史直连模型，无叶子语义）→ 保持 NULL

与网关运行时 resolve_leaf_model 逻辑保持一致（此处仅处理存量数据回填）。

用法：cd ~/proj/llm-gateway && python3 scripts/backfill_leaf_model.py [--limit N]
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from gateway.settings import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias, UPSTREAM_TO_LEAF  # noqa: E402
from gateway.db import mysql_exec  # noqa: E402

_TABLE = "llm_usage_logs"

# 历史通道命名的叶子映射（一切皆模型改造前曾用，仅用于回填，不改网关运行时 UPSTREAM_TO_LEAF）
_HIST_UPSTREAM_TO_LEAF: dict[str, str] = {
    "ark-coding-plan": "ark-jiangyj/dsv4f",      # 个人账号曾用名
    "ark-coding-plan-pro": "ark-feishu/dsv4f",    # feishu 曾用名
    "ark-agent-plan": "ark-doubao/dsv4f",         # doubao 曾用名
    "oc-dsv4f": "oc/dsv4f",                       # oc 通道曾用名
}


def leaf_from_fields(model_name: str, upstream_id: str) -> str | None:
    """按字段推断叶子；无法确定返回 None（不改动）。"""
    # 1. 有通道 id → 精确映射（当前 + 历史命名）
    if upstream_id:
        leaf = UPSTREAM_TO_LEAF.get(upstream_id) or _HIST_UPSTREAM_TO_LEAF.get(upstream_id)
        if leaf:
            return leaf
    # 2. 别名 → 正式名
    resolved = resolve_alias(model_name or "")
    if resolved != (model_name or ""):
        cfg = MODEL_CONFIGS.get(resolved)
        if cfg and "upstreams" not in cfg:
            return resolved
    # 3. 本身就是内联叶子
    cfg = MODEL_CONFIGS.get(resolved)
    if cfg and "upstreams" not in cfg:
        return resolved
    # 4. 无法确定 → None
    return None


def fetch_candidates(limit: int | None) -> list[dict]:
    """取待回填行。

    只回填两类（保守，避免把历史直连模型臆造成叶子）：
    A. 有 upstream_id 的（一切皆模型后、leaf 引入前的记录，通道精确可映射）
    B. model_name 本身就是某一「当前内联叶子」（MODEL_CONFIGS 无 upstreams 的 key）
    其余历史直连模型（deepseek-chat、gpt-4o-mini 等，无叶子语义）一律跳过。
    """
    leaves = [k for k, cfg in MODEL_CONFIGS.items() if "upstreams" not in cfg]
    ph = ",".join(["%s"] * len(leaves))
    where = (
        "leaf_model IS NULL AND (upstream_id IS NOT NULL "
        f"OR model_name IN ({ph}))"
    )
    sql = f"SELECT id, model_name, upstream_id FROM {_TABLE} WHERE {where}"
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = mysql_exec(sql, tuple(leaves))
    return rows or []


def main() -> None:
    limit = None
    dry = False
    if len(sys.argv) > 2 and sys.argv[1] == "--limit":
        limit = int(sys.argv[2])
    if "--dry" in sys.argv:
        dry = True
    cands = fetch_candidates(limit)
    print(f"待回填候选: {len(cands)} 条 ({'DRY-RUN 只预览' if dry else '实际写入'})")
    updated = 0
    skipped = 0
    for row in cands:
        leaf = leaf_from_fields(row.get("model_name") or "", row.get("upstream_id") or "")
        if not leaf:
            skipped += 1
            continue
        if dry:
            print(f"  {row['id']}: {row.get('model_name')!r} + {row.get('upstream_id')!r} -> {leaf!r}")
            updated += 1
            continue
        mysql_exec(
            f"UPDATE {_TABLE} SET leaf_model=%s WHERE id=%s",
            (leaf, row["id"]),
        )
        updated += 1
    print(f"已完成: 回填 {updated}，跳过(无叶子语义) {skipped}")


if __name__ == "__main__":
    main()
