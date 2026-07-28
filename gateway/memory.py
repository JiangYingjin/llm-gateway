from .settings import (
    MEM0_BASE, MEM0_VECTOR_PATH, MEM0_LLM_MODEL, MEM0_EMBEDDER_MODEL,
    MEM0_SEARCH_LIMIT, MEM0_CONTEXT_TEMPLATE, MEM0_MAX_RETRIES, MEM0_RETRY_BACKOFF_BASE,
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
)


def _get_mem0_config():
    return {
        "vector_store": {"provider": "qdrant", "config": {"path": MEM0_VECTOR_PATH}},
        "llm": {"provider": "openrouter", "config": {"model": MEM0_LLM_MODEL, "api_key": OPENROUTER_API_KEY}},
        "embedder": {"provider": "openai", "config": {"model": MEM0_EMBEDDER_MODEL, "api_key": OPENROUTER_API_KEY}},
    }


def add_memory(messages, user_id):
    from mem0 import Memory
    config = _get_mem0_config()
    m = Memory.from_config(config)
    m.add(messages, user_id=user_id, output_format="v1.1")


def search_memory(query, user_id, limit=None):
    from mem0 import Memory
    config = _get_mem0_config()
    m = Memory.from_config(config)
    return m.search(query, user_id=user_id, limit=limit or MEM0_SEARCH_LIMIT)


def get_memory(user_id):
    from mem0 import Memory
    config = _get_mem0_config()
    m = Memory.from_config(config)
    return m.get_all(user_id=user_id)


def build_messages_with_memory(messages, user_id, prompt):
    from mem0 import Memory
    config = _get_mem0_config()
    m = Memory.from_config(config)
    memories = m.search(prompt, user_id=user_id, limit=MEM0_SEARCH_LIMIT)
    if memories:
        context = MEM0_CONTEXT_TEMPLATE.format(memories="\n".join(r["memory"] for r in memories))
        system_msg = next((msg for msg in messages if msg.get("role") == "system"), None)
        if system_msg:
            system_msg["content"] = context + "\n\n" + system_msg["content"]
        else:
            messages = [{"role": "system", "content": context}] + messages
    return messages
