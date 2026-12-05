#!/usr/bin/env python3
"""CPA 透明数据面映射与 SSE 探测单测。"""

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.adapters.cpa_proxy import _cpa_upstream_path, _cpa_ws_url, _iter_sse_events, _normalize_cpa_fast_mode, _ws_observe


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


def test_websocket_path_and_observation_are_side_effect_free():
    assert _cpa_ws_url("/v1/responses", "x=1") == "ws://127.0.0.1:8034/v1/responses?x=1"
    state = {"events": {}, "ttft": None, "usage": {}, "service_tier": None, "completed": False}
    _ws_observe('{"type":"response.output_text.delta","delta":"ok"}', 0.0, state)
    _ws_observe('{"type":"response.completed","response":{"service_tier":"priority","usage":{"input_tokens":3,"output_tokens":2}}}', 0.0, state)
    assert state["events"] == {"response.output_text.delta": 1, "response.completed": 1}
    assert state["usage"]["total_tokens"] == 5
    assert state["service_tier"] == "priority"
    assert state["completed"] is True


def test_fast_mode_alias_is_normalized_only_for_cpa_compatibility():
    assert _normalize_cpa_fast_mode(b'{"model":"gpt-5.6-sol","service_tier":"fast"}') == b'{"model":"gpt-5.6-sol","service_tier":"priority"}'
    original = b'{"model":"gpt-5.6-sol","service_tier":"default"}'
    assert _normalize_cpa_fast_mode(original) == original


if __name__ == "__main__":
    test_path_mapping()
    test_sse_parser_accepts_crlf_and_data_without_space()
    print("2/2 通过")
