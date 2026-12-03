import asyncio

import pytest

from gateway.deepseek_count import (
    DEEPSEEK_COUNT_URL,
    count_anthropic_tokens,
    upstream_model,
)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


@pytest.mark.parametrize("name,expected", [
    ("", "deepseek-flash"),
    ("main", "deepseek-flash"),
    ("ds/flash", "deepseek-flash"),
    ("ds/f", "deepseek-flash"),
    ("dsv4f", "deepseek-flash"),
    ("dsv4f:none", "deepseek-flash"),
    ("or/dsf", "deepseek-flash"),
    ("deepseek-flash", "deepseek-flash"),
    ("deepseek-v4-pro", "deepseek-v4-pro"),
    ("flash", None),
    ("gpt-4o", None),
    ("unknown-model", None),
])
def test_upstream_model_maps_only_deepseek_family(name, expected):
    assert upstream_model(name) == expected


def _install(monkeypatch, client, api_key="sk-test"):
    monkeypatch.setattr("gateway.deepseek_count.DEEPSEEK_API_KEY", api_key)
    monkeypatch.setattr("gateway.deepseek_count.get_client", lambda proxy=None: client)


def test_count_anthropic_tokens_forwards_minimal_payload(monkeypatch):
    client = FakeClient(FakeResponse({"input_tokens": 77}))
    _install(monkeypatch, client)
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"name": "lookup", "input_schema": {"type": "object"}}]

    total = asyncio.run(count_anthropic_tokens({
        "model": "ds/flash",
        "system": "be concise",
        "messages": messages,
        "tools": tools,
        "user_id": "u-1",
        "use_memory": True,
    }))

    assert total == 77
    url, kwargs = client.calls[0]
    assert url == DEEPSEEK_COUNT_URL
    assert kwargs["headers"]["Authorization"] == "Bearer sk-test"
    assert kwargs["json"] == {
        "model": "deepseek-flash",
        "system": "be concise",
        "messages": messages,
        "tools": tools,
    }


def test_count_anthropic_tokens_returns_none_on_http_error(monkeypatch):
    client = FakeClient(FakeResponse({"error": "bad"}, status_code=400))
    _install(monkeypatch, client)

    total = asyncio.run(count_anthropic_tokens({
        "model": "ds/flash", "messages": [{"role": "user", "content": "hi"}],
    }))

    assert total is None


def test_count_anthropic_tokens_returns_none_on_exception(monkeypatch):
    client = FakeClient(error=RuntimeError("boom"))
    _install(monkeypatch, client)

    total = asyncio.run(count_anthropic_tokens({
        "model": "ds/flash", "messages": [{"role": "user", "content": "hi"}],
    }))

    assert total is None


def test_count_anthropic_tokens_skips_without_api_key(monkeypatch):
    client = FakeClient(FakeResponse({"input_tokens": 77}))
    _install(monkeypatch, client, api_key="")

    total = asyncio.run(count_anthropic_tokens({
        "model": "ds/flash", "messages": [{"role": "user", "content": "hi"}],
    }))

    assert total is None
    assert client.calls == []


def test_count_anthropic_tokens_skips_empty_messages(monkeypatch):
    client = FakeClient(FakeResponse({"input_tokens": 77}))
    _install(monkeypatch, client)

    assert asyncio.run(count_anthropic_tokens({"model": "ds/flash", "messages": []})) is None
    assert client.calls == []