from gateway.ir import (
    chat_response_to_responses,
    chat_to_request,
    request_to_chat,
    request_to_responses,
    responses_to_request,
)


def test_responses_tool_output_uses_output_and_preserves_call_id():
    request = responses_to_request({
        "model": "demo",
        "input": [{"type": "function_call_output", "call_id": "call_1", "output": "北京"}],
    })
    encoded = request_to_chat(request)
    assert encoded.body["messages"] == [{"role": "tool", "content": "北京", "tool_call_id": "call_1"}]
    assert not encoded.diagnostics


def test_structured_tool_output_is_explicitly_diagnosed_when_downgraded():
    request = responses_to_request({
        "model": "demo",
        "input": [{"type": "function_call_output", "call_id": "call_1", "output": [{"type": "text", "text": "ok"}]}],
    })
    encoded = request_to_chat(request)
    assert encoded.body["messages"][0]["content"] == "ok"
    assert encoded.diagnostics[0].code == "structured_tool_output"


def test_responses_native_fields_survive_request_roundtrip():
    request = responses_to_request({
        "model": "demo",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "previous_response_id": "resp_1",
        "metadata": {"trace": "x"},
        "store": True,
        "include": ["reasoning.encrypted_content"],
    })
    encoded = request_to_responses(request)
    assert encoded.body["previous_response_id"] == "resp_1"
    assert encoded.body["metadata"] == {"trace": "x"}
    assert encoded.body["store"] is True
    assert encoded.body["include"] == ["reasoning.encrypted_content"]


def test_chat_tool_call_and_result_become_canonical_items():
    request = chat_to_request({
        "model": "demo",
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": '{"city":"Beijing"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
    })
    assert [item.type for item in request.input_items] == ["message", "function_call", "function_call_output"]
    assert request.input_items[1].data["call_id"] == "call_1"
    assert request.input_items[2].data["output"] == "sunny"


def test_unknown_item_is_not_silently_dropped():
    request = responses_to_request({"model": "demo", "input": [{"type": "vendor_item", "value": 1}]})
    encoded = request_to_chat(request)
    assert encoded.diagnostics[0].code == "unsupported_item"
    assert encoded.diagnostics[0].severity == "error"


def test_responses_function_tool_is_normalized_for_chat():
    request = responses_to_request({
        "model": "demo",
        "tools": [{"type": "function", "name": "weather", "parameters": {}}],
    })
    encoded = request_to_chat(request)
    assert encoded.body["tools"] == [{
        "type": "function", "function": {"name": "weather", "parameters": {}}
    }]


def test_unknown_top_level_fields_survive_response_roundtrip():
    request = responses_to_request({
        "model": "demo", "input": [], "vendor_trace": {"id": "trace-1"},
    })
    encoded = request_to_responses(request)
    assert encoded.body["vendor_trace"] == {"id": "trace-1"}


def test_chat_response_encoder_preserves_tool_identity_and_usage():
    encoded = chat_response_to_responses({
        "choices": [{"message": {"content": "ok", "tool_calls": [{
            "id": "call_1", "function": {"name": "weather", "arguments": "{}"},
        }]}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    }, "demo", response_id="resp_1")
    assert encoded["id"] == "resp_1"
    assert encoded["usage"]["total_tokens"] == 5
    assert encoded["output"][1]["call_id"] == "call_1"


def test_reasoning_encrypted_content_dropped_is_diagnosed():
    request = responses_to_request({
        "model": "demo",
        "input": [{
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "thought"}],
            "encrypted_content": "gAAAAAB...",
        }],
    })
    encoded = request_to_chat(request)
    codes = [d.code for d in encoded.diagnostics]
    assert "encrypted_content_dropped" in codes
    assert "reasoning_downgrade" in codes


def test_message_metadata_dropped_is_diagnosed():
    request = responses_to_request({
        "model": "demo",
        "input": [{
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "hi"}],
            "id": "msg_1", "status": "completed",
        }],
    })
    encoded = request_to_chat(request)
    codes = [d.code for d in encoded.diagnostics]
    assert "message_metadata_dropped" in codes
    # 诊断中应列出被丢弃的字段名
    diag = next(d for d in encoded.diagnostics if d.code == "message_metadata_dropped")
    assert "id" in diag.message
    assert "status" in diag.message
