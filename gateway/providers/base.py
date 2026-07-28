"""Provider 基础类型与常量"""

from typing import Iterator, Tuple

# Chunk type constants
CHUNK_CONTENT = "content"
CHUNK_REASONING = "reasoning"
CHUNK_IMAGES = "images"
CHUNK_TOOL_CALLS = "tool_calls"
CHUNK_TOOL_CALL_DELTA = "tool_calls_delta"
CHUNK_GENERATION_ID = "generation_id"


def error_yield(msg: str) -> Iterator[Tuple[str, str, dict]]:
    yield (f"\n\n{msg}", "content", {"completion_tokens": 0, "prompt_tokens": 0})


def stream_log(config, model_name, body, **kwargs):
    """Log streaming error to MongoDB (lazy import to avoid circular deps)."""
    try:
        from ..logging.stream_log import write_async as w
        w(model=model_name, request_body=body, **kwargs)
    except Exception:
        pass


def try_error_body(resp, err_cls=Exception):
    """Try to extract error body from response."""
    try:
        return resp.json()
    except Exception:
        return {"error": str(err_cls)}
