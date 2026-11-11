from unittest import mock

from gateway.chat import ChatCompletions
from gateway.router import resolve_and_merge
from gateway.settings import MODEL_CONFIGS


def test_dual_protocol_leaf_uses_responses_when_requested():
    """未声明接入偏好的双协议叶子，仍按客户端请求协议选择原生 Responses。"""
    cfg = {
        "model_name": "demo",
        "channel": "openrouter",
        "protocol": "openai-chat-completions",
        "_leaf_model": "demo",
    }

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


def test_or_dsv4f_leaf_responses_preference_wins_over_dual_protocol():
    """or/dsv4f 声明 `_responses_protocol`：Responses 客户端必须经 Chat 兼容层接入。

    OpenRouter 的 `/responses` 桥接会把 function_call 参数聚合成单个 delta，既丢失
    增量事件（客户端不展示的 reasoning 变体），也让 TPS 采样窗口不可用。
    """
    cfg = dict(MODEL_CONFIGS["or/dsv4f"])

    resolved, protocol = resolve_and_merge(
        cfg, affinity_key=lambda: None, requested_protocol="openai-responses",
    )

    assert resolved["protocol"] == "openai-chat-completions"
    assert protocol == "openai-chat-completions"


def test_strategy_alias_keeps_leaf_responses_preference():
    """策略别名（kilo→dsv4f）先选叶子再选协议，不得丢失叶子声明。"""
    cfg = dict(MODEL_CONFIGS["dsv4f"])
    cfg["_leaf_model"] = "dsv4f"
    cfg["candidates"] = ["or/dsv4f"]

    resolved, protocol = resolve_and_merge(
        cfg, affinity_key=lambda: None, requested_protocol="openai-responses",
    )

    assert resolved["_leaf_model"] == "or/dsv4f"
    assert protocol == "openai-chat-completions"
    assert resolved["protocol"] == "openai-chat-completions"


def test_chat_max_completion_tokens_is_forwarded_and_capped_by_leaf():
    request = ChatCompletions.from_body(
        {
            "model": "kilo",
            "messages": [{"role": "user", "content": "ping"}],
            "max_completion_tokens": 16384,
        },
        "Bearer sk-jiangyj",
    )

    with mock.patch("gateway.router.choose", return_value=("or/dsv4f", "test")):
        _provider, config, _provider_name, _preset = request._route_request(
            request.messages, False, request._extract_request_params(),
        )

    assert config["_leaf_model"] == "or/dsv4f"
    assert config["max_tokens"] == 16384
