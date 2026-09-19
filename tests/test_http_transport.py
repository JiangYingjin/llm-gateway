import asyncio
from unittest import mock

from gateway.providers.transport import HTTPTransport, TransportRequest


class _Response:
    status_code = 201
    headers = {"content-type": "application/json"}

    async def aread(self):
        return b'{"ok":true}'

    async def aclose(self):
        return None


class _Client:
    def __init__(self):
        self.request_args = None
        self.response = _Response()

    def build_request(self, *args, **kwargs):
        self.request_args = (args, kwargs)
        return object()

    async def send(self, request, *, stream):
        assert stream is True
        return self.response


def test_http_transport_keeps_payload_and_response_out_of_protocol():
    async def run():
        client = _Client()
        with mock.patch("gateway.providers.transport.get_client", return_value=client):
            result = await HTTPTransport(proxy="").request(
                TransportRequest(
                    "https://example.test/responses",
                    {"Authorization": "Bearer test"},
                    {"model": "demo"},
                ),
            )
        assert result == (201, {"content-type": "application/json"}, b'{"ok":true}')
        args, kwargs = client.request_args
        assert args == ("POST", "https://example.test/responses")
        assert kwargs["json"] == {"model": "demo"}
        assert kwargs["headers"]["Authorization"] == "Bearer test"

    asyncio.run(run())
