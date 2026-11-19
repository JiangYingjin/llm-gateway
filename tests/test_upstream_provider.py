"""上游供应商字段（upstream_provider）回归测试。

来源：OpenRouter 在「带 usage 的末帧」顶层返回实际服务的供应商（如 Alibaba）。
约束：
  1. 它必须进入内部 usage，供 MySQL / MongoDB 落库；
  2. 它不得进入 normalize_usage，避免改变对客户端的响应契约。
"""

from gateway.providers.openai_chat_stream import usage_from_chunk
from gateway.response import normalize_usage


def test_usage_from_chunk_captures_provider():
    chunk = {
        "provider": "Alibaba",
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 900},
        },
    }
    usage = usage_from_chunk(chunk, {})
    assert usage["upstream_provider"] == "Alibaba"
    assert usage["prompt_tokens"] == 1000
    assert usage["cache_read_tokens"] == 900


def test_usage_from_chunk_accepts_provider_name_alias():
    chunk = {
        "provider_name": "PrimeIntellect",
        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
    }
    assert usage_from_chunk(chunk, {})["upstream_provider"] == "PrimeIntellect"


def test_usage_from_chunk_without_provider_omits_field():
    usage = usage_from_chunk({"usage": {"prompt_tokens": 10, "completion_tokens": 1}}, {})
    assert "upstream_provider" not in usage


def test_normalize_usage_does_not_leak_upstream_provider():
    normalized = normalize_usage({"prompt_tokens": 10, "completion_tokens": 1,
                                  "upstream_provider": "Alibaba"})
    assert "upstream_provider" not in normalized
