import asyncio

import pytest

from gateway.providers.transport import (
    FirstEventTimeoutError,
    SSETransport,
    aiter_first_event_timeout,
)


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


def test_generic_first_event_timeout_preserves_post_first_events():
    async def source():
        yield "first"
        await asyncio.sleep(0.02)
        yield "second"

    async def run():
        items = [
            item async for item in aiter_first_event_timeout(source(), 0.001)
        ]
        assert items == ["first", "second"]

    asyncio.run(run())


def test_generic_first_event_timeout_closes_slow_source():
    closed = False

    async def source():
        nonlocal closed
        try:
            await asyncio.sleep(0.02)
            yield "never"
        finally:
            closed = True

    async def run():
        with pytest.raises(FirstEventTimeoutError):
            async for _ in aiter_first_event_timeout(source(), 0.001):
                pass
        assert closed is True

    asyncio.run(run())
