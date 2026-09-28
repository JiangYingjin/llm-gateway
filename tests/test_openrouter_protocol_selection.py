from gateway.router import resolve_and_merge
from gateway.settings import MODEL_CONFIGS


def test_direct_openrouter_leaf_uses_responses_when_requested():
    cfg = dict(MODEL_CONFIGS["or/dsv4f"])

    resolved, protocol = resolve_and_merge(
        cfg, affinity_key=lambda: None, requested_protocol="openai-responses",
    )

    assert resolved["_channel_protocols"] == [
        "openai-chat-completions", "openai-responses",
    ]
    assert resolved["protocol"] == "openai-responses"
    assert protocol == "openai-responses"


def test_direct_openrouter_leaf_keeps_chat_for_chat_request():
    cfg = dict(MODEL_CONFIGS["or/dsv4f"])

    resolved, protocol = resolve_and_merge(
        cfg, affinity_key=lambda: None, requested_protocol="openai-chat-completions",
    )

    assert resolved["protocol"] == "openai-chat-completions"
    assert protocol == "openai-chat-completions"
