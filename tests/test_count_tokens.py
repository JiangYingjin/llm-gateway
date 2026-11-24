import asyncio
import json

from gateway.token_counter import count_tokens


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
    assert payload["model"] == "gemini-2.5-flash"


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


def test_count_tokens_rejects_invalid_json():
    response = asyncio.run(count_tokens(FakeRequest(b"{")))

    assert response.status_code == 400


def test_count_tokens_rejects_get():
    request = FakeRequest(b"")
    request.method = "GET"

    response = asyncio.run(count_tokens(request))

    assert response.status_code == 405
