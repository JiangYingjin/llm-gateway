import asyncio
import json
from unittest.mock import patch

import pytest

from gateway.adapters.anthropic import anthropic_count_tokens


@pytest.fixture(autouse=True)
def _no_upstream(monkeypatch):
    """单测不访问 DeepSeek；需要上游行为的用例自行覆盖。"""
    async def _none(payload):
        return None
    monkeypatch.setattr("gateway.adapters.anthropic.count_anthropic_tokens", _none)


class FakeRequest:
    method = "POST"

    def __init__(self, body):
        self._body = body

    async def body(self):
        return self._body


def _body(messages, **overrides):
    return json.dumps({
        "model": "claude-sonnet",
        "system": [{"type": "text", "text": "use concise answers"}],
        "messages": messages,
        "tools": [{"name": "lookup", "description": "look up", "input_schema": {
            "type": "object", "properties": {"q": {"type": "string"}}
        }}],
        **overrides,
    }).encode()


def test_anthropic_count_tokens_adds_fixed_cost_per_image():
    text_only = FakeRequest(_body([{"role": "user", "content": [
        {"type": "text", "text": "请看这张图"},
    ]}]))
    with_image = FakeRequest(_body([{"role": "user", "content": [
        {"type": "text", "text": "请看这张图"},
        {"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": "aW1hZ2U="
        }},
    ]}]))

    text_only_tokens = json.loads(asyncio.run(anthropic_count_tokens(text_only)).body)["input_tokens"]
    total = json.loads(asyncio.run(anthropic_count_tokens(with_image)).body)["input_tokens"]

    assert total == text_only_tokens + 258


def test_anthropic_count_tokens_includes_system_tools_and_tool_calls():
    bare = FakeRequest(json.dumps({
        "model": "claude-sonnet",
        "messages": [{"role": "user", "content": "hello"}],
    }).encode())
    rich = FakeRequest(_body([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"q": "x"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call-1", "content": "found"}
        ]},
    ]))

    bare_tokens = json.loads(asyncio.run(anthropic_count_tokens(bare)).body)["input_tokens"]
    rich_tokens = json.loads(asyncio.run(anthropic_count_tokens(rich)).body)["input_tokens"]

    assert rich_tokens > bare_tokens


def test_anthropic_count_tokens_rejects_invalid_json():
    response = asyncio.run(anthropic_count_tokens(FakeRequest(b"{")))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["message"] == "Invalid JSON"


def test_anthropic_count_tokens_reports_estimator_failure():
    request = FakeRequest(json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode())

    with patch(
        "gateway.adapters.anthropic.estimate_messages_tokens",
        side_effect=RuntimeError("estimator unavailable"),
    ):
        response = asyncio.run(anthropic_count_tokens(request))

    assert response.status_code == 500
    assert json.loads(response.body)["error"]["message"] == "词元计数失败"


def test_anthropic_count_tokens_prefers_deepseek_upstream(monkeypatch):
    async def _upstream(payload):
        assert payload["model"] == "claude-sonnet"
        return 42

    monkeypatch.setattr(
        "gateway.adapters.anthropic.count_anthropic_tokens", _upstream)
    response = asyncio.run(anthropic_count_tokens(
        FakeRequest(_body([{"role": "user", "content": "hello"}]))))

    assert response.status_code == 200
    assert json.loads(response.body)["input_tokens"] == 42
