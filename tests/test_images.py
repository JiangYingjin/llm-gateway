"""Images API 面（openai-images 协议）回归测试。

覆盖：Codex 原生 URL/鉴权头、标准 SDK multipart 归一化、模型路由与别名、
429/5xx failover、请求体脱敏、usage（image_tokens）映射与配置校验约束。
"""

import asyncio
import base64
import json
from unittest import mock

import pytest
from starlette.requests import Request

from gateway.adapters import images as images_adapter
from gateway.adapters.images import (
    _chat_style_images,
    _images_error,
    _parse_size,
    _sanitize_payload,
    _usage_from_images,
)
from gateway.providers.channel import Channel
from gateway.providers.openai_images import (
    ImagesFacadeError,
    OpenAIImagesProtocol,
    as_images_provider,
)
from gateway.router import resolve_and_merge
from gateway.settings import (
    MODEL_ALIASES,
    MODEL_CONFIGS,
    output_modalities_of,
    price_image_usage,
    resolve_alias,
)


def _run(coro):
    return asyncio.run(coro)


def _request(path="", body=b"", headers=None) -> Request:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": raw_headers, "client": ("127.0.0.1", 1234), "server": ("test", 80),
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


# ---------------- 协议层：URL / 鉴权头 ----------------

class _FakeResponse:
    status_code = 200
    content = b'{"created": 1, "data": []}'
    headers = {"content-type": "application/json"}

    async def aread(self):
        return self.content


class _FakeStream:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    def __init__(self):
        self.calls = []

    def stream(self, method, url, content=None, headers=None, timeout=None):
        self.calls.append({"url": url, "method": method, "body": json.loads(content),
                           "headers": headers, "timeout": timeout})
        return _FakeStream(_FakeResponse())


def test_codex_image_call_uses_channel_images_path_and_oauth_headers(monkeypatch, tmp_path):
    cred = tmp_path / "auth.json"
    cred.write_text(json.dumps({"tokens": {"access_token": "tok", "account_id": "acc"}}))
    fake = _FakeClient()
    monkeypatch.setattr("gateway.providers.openai_images.get_client", lambda proxy=None: fake)
    cfg = {
        "base_url": "https://chatgpt.com/backend-api",
        "images_path": "/codex/images",
        "images_timeout": 120,
        "oauth_provider": "openai-codex",
        "credential_path": str(cred),
    }
    status, headers, body, payload, url, ttft = _run(
        as_images_provider(OpenAIImagesProtocol()).image_call(
            cfg, "edits",
            {"model": "gpt-image-2", "prompt": "blue",
             "images": [{"image_url": "data:image/png;base64,AAA"}]},
            extra_headers={"x-codex-image-turn-id": "turn-1"},
        )
    )
    call = fake.calls[0]
    assert status == 200
    assert url == "https://chatgpt.com/backend-api/codex/images/edits"
    assert call["url"] == url
    assert call["method"] == "POST"
    assert call["headers"]["Authorization"] == "Bearer tok"
    assert call["headers"]["chatgpt-account-id"] == "acc"
    assert call["headers"]["x-codex-image-turn-id"] == "turn-1"
    assert call["body"]["model"] == "gpt-image-2"
    assert call["timeout"].read == 120
    assert ttft >= 0


def test_image_call_defaults_to_official_images_path_for_api_key_channel(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr("gateway.providers.openai_images.get_client", lambda proxy=None: fake)
    cfg = {"base_url": "https://api.openai.com/v1", "api_key": "sk-test", "channel": "openai"}
    _status, _headers, _body, _payload, url, _ttft = _run(
        OpenAIImagesProtocol().image_call(cfg, "generations", {"model": "gpt-image-2", "prompt": "x"})
    )
    assert url == "https://api.openai.com/v1/images/generations"
    assert fake.calls[0]["headers"]["Authorization"] == "Bearer sk-test"


def test_images_facade_rejects_non_images_leaf():
    with pytest.raises(ImagesFacadeError) as exc:
        as_images_provider(object())
    assert "无法驱动" in str(exc.value)


# ---------------- 模型注册 / 路由 ----------------

@pytest.mark.parametrize("model", ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"])
def test_image_models_registered_and_resolve_to_images_protocol(model):
    assert resolve_alias(f"codex/{model}") == model
    assert resolve_alias(f"openai/{model}") == model
    assert output_modalities_of(model) == ["image"]
    cfg, protocol = resolve_and_merge(
        dict(MODEL_CONFIGS[model]), lambda: None, requested_protocol="openai-images",
    )
    assert protocol == "openai-images"
    assert cfg["_leaf_model"].startswith("codex-")
    assert cfg["images_path"] == "/codex/images"
    assert cfg["oauth_provider"] == "openai-codex"


def test_retired_image_models_are_absent():
    # gpt-image-1 已官方下线；gpt-image-1-mini 2026-12-01 下线，网关不注册。
    for model in ("gpt-image-1", "gpt-image-1-mini"):
        assert model not in MODEL_CONFIGS
        assert f"codex/{model}" not in MODEL_ALIASES
        assert f"openai/{model}" not in MODEL_ALIASES
        assert not any(name.endswith(f"/{model}") for name in MODEL_CONFIGS)


def test_legacy_gpt_image_2_alias_resolves_to_2_6_flare():
    # 旧 Codex 内置工具/旧脚本写死 gpt-image-2；网关保留别名并标注升级。
    assert resolve_alias("gpt-image-2") == "gpt-image-2.6-flare"
    assert resolve_alias("gpt-image-2-codex") == "gpt-image-2.6-flare"
    assert resolve_alias("codex/gpt-image-2") == "gpt-image-2.6-flare"
    assert resolve_alias("openai/gpt-image-2") == "gpt-image-2.6-flare"


def test_legacy_gpt_image_2_alias_is_marked_in_response_header(monkeypatch, quiet_logs):
    seen = {}

    async def fake_image_call(self, config, kind, payload, *, extra_headers=None):
        seen["model"] = payload["model"]
        return _canned_image_response()

    monkeypatch.setattr(OpenAIImagesProtocol, "image_call", fake_image_call)
    body = json.dumps({"model": "gpt-image-2", "prompt": "a cat"}).encode()
    response = _run(images_adapter.images_generations(_request(
        "/v1/images/generations", body,
        {"content-type": "application/json", "authorization": "Bearer sk-jiangyj"},
    )))
    assert response.status_code == 200
    assert seen["model"] == "gpt-image-2.6-flare"
    assert response.headers["x-image-model-alias"] == "gpt-image-2 -> gpt-image-2.6-flare"


def test_direct_image_leaf_keeps_images_protocol():
    cfg, protocol = resolve_and_merge(
        dict(MODEL_CONFIGS["codex-zdevin/gpt-image-2.6-flare"]), lambda: None,
        requested_protocol="openai-images",
    )
    assert protocol == "openai-images"
    assert cfg["model_name"] == "gpt-image-2.6-flare"
    assert cfg["credential_path"].endswith("i.zdev.in.json")


# ---------------- 适配器：JSON / multipart / 失败分类 / 脱敏 ----------------

def test_images_error_only_failovers_on_429_and_5xx():
    assert _images_error((429, {}, b"", {}, "")) == "Images 上游 HTTP 429"
    assert _images_error((503, {}, b"", {}, "")) == "Images 上游 HTTP 503"
    assert _images_error((400, {}, b"", {}, "")) is None
    assert _images_error((401, {}, b"", {}, "")) is None


def test_sanitize_payload_drops_base64_images():
    payload = {"model": "gpt-image-2", "prompt": "x",
               "images": [{"image_url": "data:image/png;base64," + "A" * 4096}]}
    sanitized = _sanitize_payload(payload)
    assert "A" * 100 not in json.dumps(sanitized)
    assert sanitized["images"][0]["image_url"] == "data:image/png;base64,<4096 chars>"
    # 原对象不被修改
    assert "A" * 100 in payload["images"][0]["image_url"]


def test_usage_from_images_keeps_image_token_details():
    usage = _usage_from_images({
        "input_tokens": 13,
        "input_tokens_details": {"image_tokens": 0, "text_tokens": 13},
        "output_tokens": 515,
        "output_tokens_details": {"image_tokens": 515, "text_tokens": 0},
        "total_tokens": 528,
    })
    assert usage["prompt_tokens"] == 13
    assert usage["completion_tokens"] == 515
    assert usage["prompt_tokens_details"] == {"text_tokens": 13}
    assert usage["completion_tokens_details"] == {"image_tokens": 515}
    assert _parse_size("1254x1254") == (1254, 1254)


def test_price_image_usage_uses_openai_gpt_image_2_rates():
    # 生成：13 文本输入 token + 343 图片输出 token
    cost = price_image_usage({
        "input_tokens": 13,
        "input_tokens_details": {"text_tokens": 13},
        "output_tokens": 343,
        "output_tokens_details": {"image_tokens": 343},
    }, "gpt-image-2")
    assert cost["input_usd"] == pytest.approx(13 * 5e-6)
    assert cost["completion_usd"] == pytest.approx(343 * 30e-6)
    assert cost["total_usd"] == pytest.approx(13 * 5e-6 + 343 * 30e-6)

    # 编辑：1048 图片输入 token + 515 图片输出 token
    cost = price_image_usage({
        "input_tokens": 1048,
        "input_tokens_details": {"image_tokens": 1048},
        "output_tokens": 515,
        "output_tokens_details": {"image_tokens": 515},
    }, "gpt-image-2")
    assert cost["input_usd"] == pytest.approx(1048 * 8e-6)
    assert cost["completion_usd"] == pytest.approx(515 * 30e-6)


def test_price_image_usage_falls_back_without_details():
    cost = price_image_usage({"input_tokens": 1000, "output_tokens": 500}, "gpt-image-2")
    assert cost["input_usd"] == pytest.approx(1000 * 5e-6)
    assert cost["completion_usd"] == pytest.approx(500 * 30e-6)


def test_chat_style_images_build_data_urls_for_preview():
    images = _chat_style_images({
        "output_format": "jpeg",
        "data": [{"b64_json": "QUJD"}, {"b64_json": ""}, "bad"],
    })
    assert images == [{"image_url": {"url": "data:image/jpeg;base64,QUJD"}}]


def test_multipart_edit_is_normalized_to_codex_json_contract():
    boundary = "----gwtest"
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ngpt-image-2\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it blue\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"n\"\r\n\r\n2\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n"
        f"Content-Type: image/png\r\n\r\n".encode(),
        png,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    request = _request("/v1/images/edits", body,
                       {"content-type": f"multipart/form-data; boundary={boundary}"})
    payload, error = _run(images_adapter._read_payload(request, "edits"))
    assert error is None
    assert payload["model"] == "gpt-image-2"
    assert payload["prompt"] == "make it blue"
    assert payload["n"] == 2
    encoded = payload["images"][0]["image_url"]
    assert encoded.startswith("data:image/png;base64,")
    assert base64.b64decode(encoded.split(",", 1)[1]) == png


def test_multipart_edit_forwards_2_6_fields_and_markup():
    boundary = "----gwtest26"
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    markup = b"\x89PNG\r\n\x1a\n" + b"M" * 32
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ngpt-image-2.6-flare\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it blue\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"complexity\"\r\n\r\nlow\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"frame_count\"\r\n\r\n4\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"frame_duration_ms\"\r\n\r\n100\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"safety_identifier\"\r\n\r\nhash-user-1\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"output_format\"\r\n\r\ngif\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n"
        f"Content-Type: image/png\r\n\r\n".encode(),
        png,
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"markup\"; filename=\"m.png\"\r\n"
        f"Content-Type: image/png\r\n\r\n".encode(),
        markup,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    request = _request("/v1/images/edits", body,
                       {"content-type": f"multipart/form-data; boundary={boundary}"})
    payload, error = _run(images_adapter._read_payload(request, "edits"))
    assert error is None
    assert payload["model"] == "gpt-image-2.6-flare"
    assert payload["complexity"] == "low"
    assert payload["frame_count"] == 4
    assert payload["frame_duration_ms"] == 100
    assert payload["safety_identifier"] == "hash-user-1"
    assert payload["output_format"] == "gif"
    assert payload["markup"]["image_url"].startswith("data:image/png;base64,")
    assert base64.b64decode(payload["markup"]["image_url"].split(",", 1)[1]) == markup


def test_image_mime_supports_svg():
    assert images_adapter._IMAGE_MIME_BY_FORMAT["svg"] == "image/svg+xml"
    images = _chat_style_images({
        "output_format": "svg",
        "data": [{"b64_json": "PHN2Zz48L3N2Zz4="}],
    })
    assert images == [{"image_url": {"url": "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="}}]


def test_generations_rejects_multipart():
    request = _request("/v1/images/generations", b"",
                       {"content-type": "multipart/form-data; boundary=x"})
    _, error = _run(images_adapter._read_payload(request, "generations"))
    assert error is not None and error.status_code == 415


# ---------------- 适配器：端到端（假上游） ----------------

@pytest.fixture
def quiet_logs(monkeypatch):
    monkeypatch.setattr(images_adapter, "write_usage_log", lambda **kwargs: None)
    monkeypatch.setattr(images_adapter, "write_chat_log", lambda **kwargs: None)
    monkeypatch.setattr(images_adapter, "write_raw_stream_log", lambda **kwargs: None)
    monkeypatch.setattr(images_adapter, "save_generated_images", lambda rid, images: None)
    monkeypatch.setattr(images_adapter, "record_metric", lambda ctx: None)
    monkeypatch.setattr("gateway.request_executor.up_mark_failure", lambda *a, **k: {})
    monkeypatch.setattr("gateway.request_executor.up_mark_success", lambda *a, **k: {})


def _canned_image_response(status=200, prompt="seen"):
    body = {
        "created": 1,
        "data": [{"b64_json": "QUJD", "generation_id": "gen-1"}],
        "output_format": "png",
        "size": "1024x1024",
        "quality": "low",
        "usage": {"input_tokens": 5,
                  "input_tokens_details": {"text_tokens": 5},
                  "output_tokens": 100,
                  "output_tokens_details": {"image_tokens": 100}},
    }
    return (status, {"content-type": "application/json"}, json.dumps(body).encode(),
            prompt, "https://up/images", 1.234)


def test_images_generations_end_to_end_passes_through_and_rewrites_model(monkeypatch, quiet_logs):
    seen = {}
    usage_rows = []
    saved = []

    async def fake_image_call(self, config, kind, payload, *, extra_headers=None):
        seen["kind"] = kind
        seen["model"] = payload["model"]
        seen["leaf"] = config.get("_leaf_model")
        return _canned_image_response()

    monkeypatch.setattr(OpenAIImagesProtocol, "image_call", fake_image_call)
    monkeypatch.setattr(images_adapter, "write_usage_log", lambda **kwargs: usage_rows.append(kwargs))
    monkeypatch.setattr(images_adapter, "save_generated_images",
                        lambda rid, images: saved.append((rid, images)))
    monkeypatch.setitem(MODEL_ALIASES, "imgtest", "imgtest")
    monkeypatch.setitem(MODEL_CONFIGS, "imgtest", {
        "model_name": "gpt-image-2", "candidates": ["imgtest-leaf"],
        "output_modalities": ("image",),
    })
    monkeypatch.setitem(MODEL_CONFIGS, "imgtest-leaf", {
        "model_name": "upstream-image-x", "protocol": "openai-images",
        "channel": "codex-current", "output_modalities": ("image",),
    })
    body = json.dumps({"model": "imgtest", "prompt": "a cat", "size": "auto",
                       "quality": "auto", "background": "opaque"}).encode()
    response = _run(images_adapter.images_generations(_request(
        "/codex/images/generations", body,
        {"content-type": "application/json", "authorization": "Bearer sk-jiangyj"},
    )))
    assert response.status_code == 200
    assert json.loads(response.body)["data"][0]["b64_json"] == "QUJD"
    assert seen == {"kind": "generations", "model": "upstream-image-x",
                    "leaf": "imgtest-leaf"}
    assert response.headers["x-request-id"]
    # TTFT 来自 image_call 的 TTFB；cost 按上文 pricing 表计算；图片落 chat_images 供预览
    row = usage_rows[0]
    assert row["ttft"] == 1.234
    assert row["cost_usd"] > 0
    assert row["cost_completion_usd"] == pytest.approx(100 * 30e-6)
    assert row["log_type"] == "image_generation"
    assert saved and saved[0][1][0]["image_url"]["url"] == "data:image/png;base64,QUJD"


def test_images_generations_failsover_on_429(monkeypatch, quiet_logs):
    attempts = []

    async def fake_image_call(self, config, kind, payload, *, extra_headers=None):
        leaf = config.get("_leaf_model") or config.get("model_name")
        attempts.append(leaf)
        if len(attempts) == 1:
            return (429, {"content-type": "application/json"}, b'{"error":"rate"}',
                    payload, "https://up/images", 0.01)
        return _canned_image_response()

    monkeypatch.setattr(OpenAIImagesProtocol, "image_call", fake_image_call)
    monkeypatch.setitem(MODEL_ALIASES, "imgtest2", "imgtest2")
    monkeypatch.setitem(MODEL_CONFIGS, "imgtest2", {
        "model_name": "gpt-image-2", "candidates": ["imgtest2-a", "imgtest2-b"],
        "output_modalities": ("image",),
    })
    for name in ("imgtest2-a", "imgtest2-b"):
        monkeypatch.setitem(MODEL_CONFIGS, name, {
            "model_name": "gpt-image-2", "protocol": "openai-images",
            "channel": "codex-current", "output_modalities": ("image",),
        })
    body = json.dumps({"model": "imgtest2", "prompt": "x"}).encode()
    response = _run(images_adapter.images_generations(_request(
        "/v1/images/generations", body,
        {"content-type": "application/json", "authorization": "Bearer sk-jiangyj"},
    )))
    assert response.status_code == 200
    assert attempts == ["imgtest2-a", "imgtest2-b"]


def test_images_rejects_unknown_model_and_bad_auth(quiet_logs):
    body = json.dumps({"model": "nope-image", "prompt": "x"}).encode()
    unauthorized = _run(images_adapter.images_generations(_request(
        "/v1/images/generations", body, {"content-type": "application/json"})))
    assert unauthorized.status_code == 401
    missing = _run(images_adapter.images_generations(_request(
        "/v1/images/generations", body,
        {"content-type": "application/json", "authorization": "Bearer sk-jiangyj"})))
    assert missing.status_code == 404


# ---------------- 配置校验：协议与通道一致性 ----------------

def test_config_validation_requires_channel_protocol_declaration():
    from gateway.config_validation import validate_model_configs

    channel = Channel(
        base_url="https://example.test", api_key="k",
        provider="openai-responses", protocols=["openai-responses"],
        oauth_provider="openai-codex", transport="auto",
    )
    errors = validate_model_configs(
        {"leaf": {"protocol": "openai-images", "channel": "c"}}, {"c": channel},
    )
    assert any("不一致" in error for error in errors)

    channel.protocols = ["openai-responses", "openai-images"]
    assert validate_model_configs(
        {"leaf": {"protocol": "openai-images", "channel": "c"}}, {"c": channel},
    ) == []
