import asyncio

import pytest

from gateway.providers.transport import FirstEventTimeoutError, SSETransport


class _FakeSSETransport(SSETransport):
    def __init__(self, delays):
        super().__init__(connect_retries=0)
        self.delays = iter(delays)
        self.calls = 0

    async def stream(self, url, headers, payload, *, on_raw_chunk=None, body=None):
        self.calls += 1
        delay = next(self.delays)
        await asyncio.sleep(delay)
        yield {"type": "response.created", "attempt": self.calls}


def test_first_event_timeout_retry_stays_inside_transport():
    async def run():
        transport = _FakeSSETransport([0.02, 0.02, 0])
        chunks = [
            chunk async for chunk in transport.stream_with_first_event_retry(
                "https://example.test", {}, {},
                first_event_timeout=0.001,
                first_event_retries=2,
            )
        ]
        assert chunks == [{"type": "response.created", "attempt": 3}]
        assert transport.calls == 3

    asyncio.run(run())


def test_first_event_timeout_exhaustion_has_transport_error():
    async def run():
        transport = _FakeSSETransport([0.02, 0.02])
        with pytest.raises(FirstEventTimeoutError):
            async for _ in transport.stream_with_first_event_retry(
                "https://example.test", {}, {},
                first_event_timeout=0.001,
                first_event_retries=1,
            ):
                pass
        assert transport.calls == 2

    asyncio.run(run())
