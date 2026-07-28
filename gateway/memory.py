import functools
import logging
import time
from .settings import (
    MEM0_BASE, MEM0_VECTOR_PATH, MEM0_LLM_MODEL, MEM0_EMBEDDER_MODEL,
    MEM0_SEARCH_LIMIT, MEM0_CONTEXT_TEMPLATE, MEM0_MAX_RETRIES, MEM0_RETRY_BACKOFF_BASE,
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
)

logger = logging.getLogger(__name__)


def _get_config():
    return {
        "vector_store": {"provider": "qdrant", "config": {"path": MEM0_VECTOR_PATH}},
        "llm": {"provider": "openrouter", "config": {"model": MEM0_LLM_MODEL, "api_key": OPENROUTER_API_KEY,
                                                      "openrouter_base_url": OPENROUTER_BASE_URL}},
        "embedder": {"provider": "openai", "config": {"model": MEM0_EMBEDDER_MODEL, "api_key": OPENROUTER_API_KEY,
                                                       "openai_base_url": OPENROUTER_BASE_URL}},
    }


@functools.lru_cache(maxsize=1)
def _get_memory():
    from mem0 import Memory
    return Memory.from_config(_get_config())


def _retry(fn, *args, **kwargs):
    last = None
    for i in range(MEM0_MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last = e
            if i < MEM0_MAX_RETRIES - 1:
                time.sleep(MEM0_RETRY_BACKOFF_BASE * (2 ** i))
                continue
    raise last


def add_memory(messages, user_id):
    if not messages or not user_id:
        return
    _retry(_get_memory().add, messages, user_id=user_id)


def search_memory(query, user_id, limit=None):
    return _retry(_get_memory().search, query, user_id=user_id, limit=limit or MEM0_SEARCH_LIMIT)


def get_memory(user_id):
    return _retry(_get_memory().get_all, user_id=user_id)


def build_messages_with_memory(messages, user_id, prompt):
    memories = search_memory(prompt, user_id, limit=MEM0_SEARCH_LIMIT)
    if not memories:
        return messages
    ctx = MEM0_CONTEXT_TEMPLATE.format(memories="\n".join(r["memory"] for r in memories))
    result = list(messages)
    if result and result[0].get("role") == "system":
        result[0]["content"] = result[0]["content"] + "\n\n" + ctx
    else:
        result.insert(0, {"role": "system", "content": ctx})
    return result
