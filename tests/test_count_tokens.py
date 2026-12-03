import asyncio
import json

import pytest

from gateway.token_counter import _openai_to_anthropic, count_tokens
from gateway.token_estimation import estimate_messages_tokens


@pytest.fixture(autouse=True)
def _no_upstream(monkeypatch):
    """单测不访问 DeepSeek；需要上游行为的用例自行覆盖。"""
    async def _none(payload):
        return None
    monkeypatch.setattr("gateway.token_counter.count_anthropic_tokens", _none)


class FakeRequest:
    method = "POST"

    def __init__(self, body):
        self._body = body

    async def body(self):
        return self._body


def test_count_tokens_estimates_text_messages():
    request = FakeRequest(json.dumps({
        "messages": [{"role": "user", "content": "hello world"}],
    }))

    response = asyncio.run(count_tokens(request))
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload["total_tokens"] > 0
    assert payload["model"] == "ds/flash"


def test_count_tokens_counts_multimodal_parts_and_images():
    text_only = FakeRequest(json.dumps({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello world"}]}],
    }))
    with_image = FakeRequest(json.dumps({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hello world"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
        ]}],
    }))

    text_tokens = json.loads(asyncio.run(count_tokens(text_only)).body)["total_tokens"]
    image_tokens = json.loads(asyncio.run(count_tokens(with_image)).body)["total_tokens"]

    assert image_tokens == text_tokens + 258


def test_deepseek_tokenizer_is_used_for_long_chinese():
    messages = [{"role": "user", "content": "人工智能基础设施的推理服务需要在延迟、吞吐和成本之间取得平衡。" * 20}]

    deepseek_tokens = estimate_messages_tokens(messages, "ds/flash")
    o200k_tokens = estimate_messages_tokens(messages, "gpt-4o")

    # 实测 o200k 对长中文高估约 46%，分流后应显著低于 o200k 计数。
    assert deepseek_tokens < o200k_tokens * 0.8


def test_deepseek_and_o200k_agree_on_english():
    messages = [{"role": "user", "content": "The quick brown fox jumps over the lazy dog. " * 20}]

    deepseek_tokens = estimate_messages_tokens(messages, "ds/flash")
    o200k_tokens = estimate_messages_tokens(messages, "gpt-4o")

    assert abs(deepseek_tokens - o200k_tokens) / o200k_tokens < 0.02


def test_count_tokens_rejects_invalid_json():
    response = asyncio.run(count_tokens(FakeRequest(b"{")))

    assert response.status_code == 400


def test_count_tokens_rejects_get():
    request = FakeRequest(b"")
    request.method = "GET"

    response = asyncio.run(count_tokens(request))

    assert response.status_code == 405


def test_count_tokens_uses_deepseek_upstream(monkeypatch):
    seen = {}

    async def _upstream(payload):
        seen.update(payload)
        return 123

    monkeypatch.setattr("gateway.token_counter.count_anthropic_tokens", _upstream)
    request = FakeRequest(json.dumps({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "你好"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1n"}},
        ]}],
    }))

    payload = json.loads(asyncio.run(count_tokens(request)).body)

    assert payload["total_tokens"] == 123
    assert payload["model"] == "ds/flash"
    assert seen["model"] == "ds/flash"
    blocks = seen["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "你好"}
    assert blocks[1]["source"] == {
        "type": "base64", "media_type": "image/png", "data": "aW1n"}


def test_openai_to_anthropic_carries_model_for_family_dispatch():
    explicit = _openai_to_anthropic({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    })
    default = _openai_to_anthropic({
        "messages": [{"role": "user", "content": "hi"}],
    })

    assert explicit["model"] == "gpt-4o"
    assert default["model"] == "ds/flash"
