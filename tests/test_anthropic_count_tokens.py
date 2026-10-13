import asyncio
import json

from gateway.adapters.anthropic import anthropic_count_tokens


class FakeRequest:
    method = "POST"

    def __init__(self, body):
        self._body = body

    async def body(self):
        return self._body


def test_anthropic_count_tokens_estimates_system_and_message_text():
    request = FakeRequest(json.dumps({
        "system": "hello",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "你好abc"},
            {"type": "image", "source": {"type": "base64", "data": "ignored"}},
        ]}],
    }).encode())

    response = asyncio.run(anthropic_count_tokens(request))

    assert response.status_code == 200
    assert json.loads(response.body) == {"input_tokens": 3}


def test_anthropic_count_tokens_rejects_invalid_json():
    response = asyncio.run(anthropic_count_tokens(FakeRequest(b"{")))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["message"] == "Invalid JSON"
