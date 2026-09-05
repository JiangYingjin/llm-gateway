#!/usr/bin/env python3
"""CPA 透明数据面映射与 SSE 探测单测。"""

import sys

sys.path.insert(0, "/opt/llm-gateway")

from gateway.adapters.cpa_proxy import _cpa_upstream_path, _iter_sse_events


def test_path_mapping():
    assert _cpa_upstream_path("models") == "/v1/models"
    assert _cpa_upstream_path("responses/resp_1/cancel") == "/v1/responses/resp_1/cancel"
    assert _cpa_upstream_path("v1/files") == "/v1/files"
    assert _cpa_upstream_path("management/config") is None
    assert _cpa_upstream_path("") is None


def test_sse_parser_accepts_crlf_and_data_without_space():
    events, tail = _iter_sse_events(
        b"data:{\"type\":\"response.output_text.delta\"}\r\n"
        b": comment\r\n"
        b"data: {\"type\":\"response.completed\"}\n\n"
        b"data: {\"type\":"
    )
    assert [e["type"] for e in events] == ["response.output_text.delta", "response.completed"]
    assert tail == b'data: {"type":'


if __name__ == "__main__":
    test_path_mapping()
    test_sse_parser_accepts_crlf_and_data_without_space()
    print("2/2 通过")
