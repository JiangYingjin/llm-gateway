import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from gateway.adapters.anthropic import anthropic_count_tokens


class FakeRequest:
    method = "POST"

    def __init__(self, body):
        self._body = body

    async def body(self):
        return self._body


def test_anthropic_count_tokens_uses_gemini_for_system_messages_images_and_tools():
    request = FakeRequest(json.dumps({
        "model": "claude-sonnet",
        "system": [{"type": "text", "text": "use concise answers"}],
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "请看这张图"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "aW1hZ2U="
                }},
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"q": "x"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-1", "content": "found"}
            ]},
        ],
        "tools": [{"name": "lookup", "description": "look up", "input_schema": {
            "type": "object", "properties": {"q": {"type": "string"}}
        }}],
    }).encode())
    count_tokens = AsyncMock(return_value=SimpleNamespace(total_tokens=37))
    client = Mock()
    client.aio.models.count_tokens = count_tokens

    with patch("gateway.adapters.anthropic.genai.Client", return_value=client) as client_factory:
        response = asyncio.run(anthropic_count_tokens(request))

    assert response.status_code == 200
    assert json.loads(response.body) == {"input_tokens": 37}
    client_factory.assert_called_once()
    kwargs = count_tokens.await_args.kwargs
    assert kwargs["model"] == "gemini-2.5-flash"
    assert "config" not in kwargs
    parts = [part for content in kwargs["contents"] for part in content.parts]
    text = "\n".join(part.text or "" for part in parts)
    assert "use concise answers" in text
    assert '"name":"lookup"' in text
    assert any(part.inline_data for part in parts)
    assert any(part.function_call for part in parts)
    assert any(content.role == "function" for content in kwargs["contents"])


def test_anthropic_count_tokens_rejects_invalid_json():
    response = asyncio.run(anthropic_count_tokens(FakeRequest(b"{")))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["message"] == "Invalid JSON"


def test_anthropic_count_tokens_reports_gemini_failure():
    client = Mock()
    client.aio.models.count_tokens = AsyncMock(side_effect=RuntimeError("upstream unavailable"))
    request = FakeRequest(json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode())

    with patch("gateway.adapters.anthropic.genai.Client", return_value=client):
        response = asyncio.run(anthropic_count_tokens(request))

    assert response.status_code == 502
    assert json.loads(response.body)["error"]["message"] == "Gemini 词元计数失败"
