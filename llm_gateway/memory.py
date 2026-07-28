"""Mem0 记忆模块：按 user_id 检索与写入记忆，供 chat_completions 按需接入。"""

import logging
import time
from datetime import datetime
from typing import Optional

from mem0 import Memory
from mem0.configs.base import MemoryConfig, LlmConfig
from mem0.embeddings.configs import EmbedderConfig
from mem0.vector_stores.configs import VectorStoreConfig

from .config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    MEM0_VECTOR_PATH,
    MEM0_LLM_MODEL,
    MEM0_EMBEDDER_MODEL,
    MEM0_SEARCH_LIMIT,
    MEM0_CONTEXT_TEMPLATE,
    MEM0_MAX_RETRIES,
    MEM0_RETRY_BACKOFF_BASE,
)

logger = logging.getLogger(__name__)
# 调试模式：本模块 DEBUG 日志打到控制台，不向 root 传播，避免重复打印
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    logger.propagate = False

_memory: Optional[Memory] = None

# 可重试的瞬时错误（embedding/API 无数据、网络、超时等）
_RETRYABLE_EXC = (ValueError, ConnectionError, TimeoutError, OSError)


def _retry_mem0_op(operation_name: str, op_fn, *args, **kwargs):
    """对 mem0 操作执行带指数退避的重试，遇瞬时错误时重试。"""
    last_exc = None
    for attempt in range(MEM0_MAX_RETRIES):
        try:
            return op_fn(*args, **kwargs)
        except _RETRYABLE_EXC as e:
            last_exc = e
            if attempt + 1 >= MEM0_MAX_RETRIES:
                raise
            delay = MEM0_RETRY_BACKOFF_BASE * (2**attempt)
            logger.warning(
                "mem0 %s retry (%d/%d) after %s, next in %.1fs",
                operation_name,
                attempt + 1,
                MEM0_MAX_RETRIES,
                e,
                delay,
            )
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def get_memory() -> Memory:
    """懒加载单例 Memory 实例。"""
    global _memory
    if _memory is None:
        logger.debug("mem0: initializing Memory (vector_path=%s)", MEM0_VECTOR_PATH)
        _memory = Memory(
            config=MemoryConfig(
                vector_store=VectorStoreConfig(
                    provider="qdrant",
                    config={"path": MEM0_VECTOR_PATH, "on_disk": True},
                ),
                llm=LlmConfig(
                    provider="openai",
                    config={
                        "model": MEM0_LLM_MODEL,
                        "api_key": OPENROUTER_API_KEY,
                        "openai_base_url": OPENROUTER_BASE_URL,
                    },
                ),
                embedder=EmbedderConfig(
                    provider="openai",
                    config={
                        "model": MEM0_EMBEDDER_MODEL,
                        "api_key": OPENROUTER_API_KEY,
                        "openai_base_url": OPENROUTER_BASE_URL,
                    },
                ),
            )
        )
    return _memory


def get_context(user_id: str, query: str, limit: int = MEM0_SEARCH_LIMIT) -> str:
    """按 user_id 与 query 检索记忆，返回可注入 system 的文本。

    Args:
        user_id: 用户/会话标识。
        query: 当前用户输入，用于语义检索。
        limit: 返回条数上限。

    Returns:
        多行文本，无记忆时返回空字符串。
    """
    try:
        mem = get_memory()
        out = _retry_mem0_op(
            "search", mem.search, query, filters={"user_id": user_id}, top_k=limit
        )
        results = out.get("results") or []
        logger.debug(
            "mem0 get_context: user_id=%r query_len=%d limit=%d results_count=%d",
            user_id,
            len(query),
            limit,
            len(results),
        )
        if not results:
            return ""
        lines = []
        for r in results:
            mem = (r.get("memory") or "").strip()
            if not mem:
                continue
            # 若有时间戳则带上前缀，便于模型做时效性判断（近因优先）
            ts = r.get("updated_at") or r.get("created_at")
            if ts:
                try:
                    if isinstance(ts, str) and "T" in ts:
                        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    else:
                        dt = ts
                    date_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(ts)[:10]
                    lines.append(f"[Time: {date_str}] {mem}")
                except Exception:
                    lines.append(mem)
            else:
                lines.append(mem)
        logger.debug(
            "mem0 get_context retrieved (%d):\n%s",
            len(lines),
            "\n".join(lines) if lines else "(empty)",
        )
        return "\n".join(lines).strip() if lines else ""
    except Exception as e:
        logger.warning(
            "mem0 get_context failed: user_id=%r error=%s", user_id, e, exc_info=True
        )
        return ""


def add_memory(messages: list, user_id: str) -> None:
    """将一轮对话写入记忆（内部由 mem0 决定 ADD/UPDATE/DELETE/NONE）。

    Args:
        messages: 至少包含一条 user 与一条 assistant，格式 [{"role": "user"|"assistant", "content": str}, ...]。
        user_id: 用户/会话标识。
    """
    if not messages or not user_id:
        logger.debug(
            "mem0 add_memory: skip empty messages=%s or user_id=%s",
            bool(messages),
            user_id,
        )
        return
    # debug: 入参摘要
    summary = []
    for i, m in enumerate(messages):
        role = m.get("role", "?")
        content = m.get("content")
        if isinstance(content, str):
            summary.append(f"{role}(len={len(content)})")
        elif isinstance(content, list):
            summary.append(f"{role}(list, items={len(content)})")
        else:
            summary.append(f"{role}(type={type(content).__name__})")
    logger.debug(
        "mem0 add_memory: user_id=%r messages_count=%d summary=%s",
        user_id,
        len(messages),
        summary,
    )
    try:
        mem = get_memory()
        out = _retry_mem0_op("add", mem.add, messages, user_id=user_id)
        # mem.add 返回 {"results": [...]}，或 {"results": [...], "relations": ...}（enable_graph 时）
        results = (
            out.get("results", [])
            if isinstance(out, dict)
            else (out if isinstance(out, list) else [])
        )
        logger.debug(
            "mem0 add_memory: success user_id=%r results_count=%d",
            user_id,
            len(results),
        )
        for i, r in enumerate(results):
            event = r.get("event", "?")
            mem_id = (r.get("id") or "")[:8]
            raw_mem = r.get("memory") or ""
            text = raw_mem
            # text = raw_mem[:80] + ("..." if len(raw_mem) > 80 else "")
            if event == "UPDATE":
                raw_prev = r.get("previous_memory") or ""
                prev = raw_prev[:60] + ("..." if len(raw_prev) > 60 else "")
                logger.debug(
                    "  [%d] event=%s id=%s... memory=%r previous_memory=%r",
                    i,
                    event,
                    mem_id,
                    text,
                    prev,
                )
            else:
                logger.debug(
                    "  [%d] event=%s id=%s... memory=%r",
                    i,
                    event,
                    mem_id,
                    text,
                )
    except Exception as e:
        logger.warning(
            "mem0 add_memory failed: user_id=%r messages_count=%d error=%s",
            user_id,
            len(messages),
            e,
            exc_info=True,
        )


def build_messages_with_memory(messages: list, user_id: str, query: str) -> list:
    """在原有 messages 中注入记忆 context。有记忆时：若首条为 system 则与其拼接，否则前插一条 system。

    Args:
        messages: 原始请求消息列表。
        user_id: mem0 用户标识。
        query: 当前用户输入，用于检索。

    Returns:
        有记忆时返回注入后的新列表（不修改原列表）；无记忆时返回原 messages。
    """
    context = get_context(user_id, query)
    if not context:
        return messages
    memory_block = MEM0_CONTEXT_TEMPLATE.format(memories=context).strip()
    if messages and messages[0].get("role") == "system":
        # 与用户自带的 system 拼接：用户 system 在前，记忆在后；content 可能为 str 或 list（多模态）
        raw = messages[0].get("content")
        if isinstance(raw, str):
            existing = raw
        elif isinstance(raw, list):
            parts = [
                item.get("text", "")
                for item in raw
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            existing = " ".join(parts) if parts else ""
        else:
            existing = ""
        merged = (existing.rstrip() + "\n\n" + memory_block).strip()
        logger.debug("mem0 system prompt sent:\n%s", merged)
        return [{"role": "system", "content": merged}] + messages[1:]
    logger.debug("mem0 system prompt sent:\n%s", memory_block)
    return [{"role": "system", "content": memory_block}] + messages
