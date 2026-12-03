"""错误响应必须带 request_id，客户端才能反查请求日志。"""

import json

import pytest
from starlette.requests import Request

from gateway import chat_completions
from gateway.adapters.responses import _request_id_error, _status_from_error
from gateway.chat import FailoverError


def _request() -> Request:
    body = json.dumps({
        "model": "demo",
        "messages": [{"role": "user", "content": "hi"}],
    }).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [(b"authorization", b"Bearer sk-jiangyj")],
        },
        receive,
    )


@pytest.mark.asyncio
async def test_chat_failover_error_returns_request_id(monkeypatch):
    class FakeCC:
        @classmethod
        def from_body(cls, *_args, **_kwargs):
            return cls()

        async def process(self):
            raise FailoverError(
                'OpenAIResponses API error (429): {"error":{"status":"RESOURCE_EXHAUSTED"}}',
                "leaf",
                request_id="rid-429",
            )

    monkeypatch.setattr("gateway.ChatCompletions", FakeCC)
    response = await chat_completions(_request())

    assert response.status_code == 429
    assert response.headers["x-request-id"] == "rid-429"
    body = json.loads(response.body)
    assert body["request_id"] == "rid-429"
    assert "request_id" not in body["error"]
    assert "[request_id=rid-429]" in body["error"]["message"]
    assert body["error"]["code"] == 429


def test_request_id_error_body_and_header():
    response = _request_id_error(
        "rid-500",
        'OpenAIResponses API error (429): {"error":{"status":"RESOURCE_EXHAUSTED"}}',
    )
    assert response.status_code == 429
    assert response.headers["x-request-id"] == "rid-500"
    body = json.loads(response.body)
    assert body["request_id"] == "rid-500"
    assert "request_id" not in body["error"]
    assert "[request_id=rid-500]" in body["error"]["message"]


def test_status_from_error():
    assert _status_from_error("OpenAIResponses API error (429): quota") == 429
    assert _status_from_error("Responses 上游 HTTP 503") == 503
    assert _status_from_error("unknown failure") == 502