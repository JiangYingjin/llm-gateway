"""失败日志必须记录实际尝试过的叶子模型。

2026-11-27 生产事故：OpenRouter 404 的失败记录 `leaf_model=null`，Django 日志页
无法判断请求落在哪个端点上。根因是 `_generate_and_log` 的错误分支调用
`write_chat_log_mongo` 时没有传 `leaf_model`。
"""
import asyncio

import pytest
from unittest import mock

from gateway import chat as chat_mod
from gateway.chat import ChatCompletions, FailoverError
from gateway.events import Event, EventKind


OR_404 = (
    'openai-chat-completions API error (404): {"error":{"message":'
    '"No endpoints found for deepseek/deepseek-v4.1-flash-1017."}}'
)


class _ErrorProvider:
    def __init__(self, message: str):
        self.message = message

    async def generate(self, _config):
        yield Event(EventKind.UPSTREAM_ERROR, self.message, None, {"phase": "before_emit"})


def test_failure_log_records_attempted_leaf():
    captured: list[dict] = []
    request = ChatCompletions.from_body(
        {"model": "demo-route", "messages": [{"role": "user", "content": "hi"}]},
        "Bearer sk-jiangyj",
    )
    config = {
        "model_name": "deepseek/deepseek-v4.1-flash-1017",
        "channel": "openrouter",
        "_leaf_model": "or-pi/dsf",
        "_plan": [],
    }

    async def run():
        return await request._generate_and_log(
            _ErrorProvider(OR_404), config, request_model="demo-route", stream=False,
            provider_name="openai-chat-completions",
        )

    with mock.patch.object(chat_mod, "write_chat_log_mongo", lambda **kw: captured.append(kw)), \
            mock.patch.object(chat_mod, "record_metric", lambda *a, **kw: None), \
            mock.patch.object(chat_mod, "notify_all_down", lambda *a, **kw: None), \
            mock.patch("gateway.request_executor.up_mark_failure"), \
            mock.patch("gateway.request_executor.up_mark_success"), \
            mock.patch("gateway.request_executor.notify_failover"):
        with pytest.raises(FailoverError) as excinfo:
            asyncio.run(run())

    assert excinfo.value.leaf_model == "or-pi/dsf"
    assert excinfo.value.request_id
    # 失败路径既有两处写入（UPSTREAM_ERROR 分支 + 异常兜底），两处都必须带叶子。
    assert captured
    assert {log["leaf_model"] for log in captured} == {"or-pi/dsf"}
    assert all(log["status"] == "error" for log in captured)
    assert any("No endpoints found" in (log.get("error_message") or "") for log in captured)
    # 失败路径同样要落生命周期事实，智能体才能区分“单次失败”和“切换后仍失败”。
    assert all(log.get("failover_count") == 0 for log in captured)
    assert all(log.get("termination") == "error" for log in captured)
    assert all(isinstance(log.get("attempts"), list) and log["attempts"] for log in captured)


def test_stream_error_delta_includes_request_id():
    request = ChatCompletions.from_body(
        {"model": "demo-route", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        "Bearer sk-jiangyj",
    )
    config = {
        "model_name": "deepseek/deepseek-v4.1-flash-1017",
        "channel": "openrouter",
        "_leaf_model": "or-pi/dsf",
        "_plan": [],
    }

    async def run():
        response = await request._generate_and_log(
            _ErrorProvider(OR_404), config, request_model="demo-route", stream=True,
            provider_name="openai-chat-completions",
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return b"".join(
            chunk.encode() if isinstance(chunk, str) else chunk for chunk in chunks
        ).decode()

    with mock.patch.object(chat_mod, "write_chat_log_mongo", lambda **kw: None), \
            mock.patch.object(chat_mod, "record_metric", lambda *a, **kw: None), \
            mock.patch.object(chat_mod, "notify_all_down", lambda *a, **kw: None), \
            mock.patch("gateway.request_executor.up_mark_failure"), \
            mock.patch("gateway.request_executor.up_mark_success"), \
            mock.patch("gateway.request_executor.notify_failover"):
        text = asyncio.run(run())

    assert "No endpoints found" in text
    assert "[request_id=" in text