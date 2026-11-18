"""OpenAI Images API 适配器（Codex 原生图像契约 + 标准 SDK 兼容）。

对外面：
    POST /v1/images/generations   POST /v1/images/edits
    POST /images/generations      POST /images/edits
    POST /codex/images/generations  POST /codex/images/edits   （Codex 客户端 base_url=/codex）
    （以及 /codex/v1/images/* 同义入口）

两条入站编码：
- **Codex 原生**：JSON，编辑图以 ``images:[{image_url|file_id}]`` 传（客户端 image_gen 工具的实现）；
- **标准 OpenAI SDK**：edits 用 multipart/form-data 上传 ``image``/``mask``，本适配器归一化为
  上游 Images JSON（data URL），保证两种客户端落到同一上游契约。

出站统一走 ``openai-images`` 协议：模型名按网关「一切皆模型」解析为叶子，候选间用
``RequestExecutor.execute_call`` 复用 429/5xx failover、健康冷却与观测。
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Optional

from starlette.responses import Response

from ..observability import RequestContext, RequestLifecycle, record_metric
from ..providers.context import ProtocolContext
from ..providers.openai_images import (
    PASSTHROUGH_REQUEST_HEADERS,
    PASSTHROUGH_RESPONSE_HEADERS,
    as_images_provider,
)
from ..providers.registry import create_provider
from ..request_executor import RequestExecutor
from ..router import resolve_and_merge
from ..secrets import validate_api_auth
from ..settings import MODEL_CONFIGS, output_modalities_of, price_image_usage, resolve_alias
from ..logging.completions import write_async as write_chat_log
from ..logging.stream_log import write_async as write_raw_stream_log
from ..logging.usage import gen_request_id, write_async as write_usage_log
from ..storage.images import save_async as save_generated_images

logger = logging.getLogger(__name__)

_DATA_URL_PLACEHOLDER = "data:{};base64,<{} chars>"
# multipart 里允许透传的标量字段（与 Codex Images API 请求体同名）。
_MULTIPART_SCALARS = (
    "model", "prompt", "n", "size", "quality", "complexity", "background",
    "output_format", "output_compression", "moderation", "response_format",
    "safety_identifier", "input_fidelity", "frame_count", "frame_duration_ms",
    "user",
)
_MULTIPART_INTS = ("n", "output_compression", "frame_count", "frame_duration_ms")
# 旧 Codex 内置工具/旧脚本写死的模型名；命中时在响应头标注实际落到的 2.6 模型。
LEGACY_IMAGE_ALIASES = {
    "gpt-image-2": "gpt-image-2.6-flare",
    "gpt-image-2-codex": "gpt-image-2.6-flare",
    "codex/gpt-image-2": "gpt-image-2.6-flare",
    "openai/gpt-image-2": "gpt-image-2.6-flare",
}


def _error(message: str, status: int, code: str = "invalid_request_error",
           err_type: str = "invalid_request_error") -> Response:
    return Response(
        json.dumps({"error": {"message": message, "type": err_type, "code": code}},
                   ensure_ascii=False),
        status_code=status,
        media_type="application/json",
    )


def _summarize_data_url(url: str) -> str:
    if not isinstance(url, str) or not url.startswith("data:"):
        return url if isinstance(url, str) else "[image]"
    head, _, payload = url.partition(",")
    mime = head[len("data:"):].split(";", 1)[0] or "image/*"
    return _DATA_URL_PLACEHOLDER.format(mime, len(payload))


def _sanitize_payload(payload: dict) -> dict:
    """请求体脱敏：编辑图的 base64 只保留 mime 与长度，避免多 MB 入库。"""
    out = dict(payload)
    images = out.get("images")
    if isinstance(images, list):
        out["images"] = [
            {**item, "image_url": _summarize_data_url(item.get("image_url", ""))}
            if isinstance(item, dict) else item
            for item in images
        ]
    return out


def _usage_from_images(usage: Optional[dict]) -> dict:
    """上游 Images usage → 网关统一 usage。

    保留 input/output 两侧的 text/image token 明细：cost 计算（price_image_usage）
    要靠它们区分 $5/M 文本输入、$8/M 图片输入与 $30/M 图片输出。
    """
    if not usage:
        return {}
    in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    in_det = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    out_det = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached = int(in_det.get("cached_tokens") or 0)
    result = {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "cache_read_tokens": cached,
        "input_tokens": max(0, in_tok - cached),
    }
    in_details = {}
    for key in ("text_tokens", "image_tokens", "cached_tokens"):
        if in_det.get(key):
            in_details[key] = int(in_det[key])
    if in_details:
        result["prompt_tokens_details"] = in_details
    out_details = {}
    for key in ("text_tokens", "image_tokens"):
        if out_det.get(key):
            out_details[key] = int(out_det[key])
    if out_details:
        result["completion_tokens_details"] = out_details
    return result


def _parse_size(size: Any) -> tuple[Optional[int], Optional[int]]:
    if isinstance(size, str) and "x" in size.lower():
        try:
            w, h = size.lower().split("x", 1)
            return int(w), int(h)
        except (TypeError, ValueError):
            return None, None
    return None, None


def _response_images(obj: dict) -> list[dict]:
    items = obj.get("data") if isinstance(obj.get("data"), list) else []
    width, height = _parse_size(obj.get("size"))
    out = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        b64 = item.get("b64_json") or ""
        meta = {
            "image_index": index,
            "format": obj.get("output_format") or "png",
            "size": obj.get("size"),
            "size_chars": len(b64),
            "has_base64": bool(b64),
            "width": width,
            "height": height,
        }
        if item.get("generation_id"):
            meta["generation_id"] = item["generation_id"]
        out.append(meta)
    return out


def _response_summary(obj: dict) -> str:
    metas = _response_images(obj)
    if not metas:
        return ""
    parts = [
        f"{meta.get('format') or 'png'} {meta.get('size') or '?'} "
        f"{round((meta.get('size_chars') or 0) / 1024 / 1024, 2)}MB"
        for meta in metas
    ]
    return f"[image x{len(metas)}] " + "; ".join(parts)


_IMAGE_MIME_BY_FORMAT = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "svg": "image/svg+xml",
}


def _chat_style_images(obj: dict) -> list[dict]:
    """把 Images 响应的 b64_json 转成 chat 侧图片结构，供 storage.images 落 Mongo。

    Django 日志页的「生成图片预览」按 request_id 读 ``default.chat_images``
    （字段 ``base64`` 是 data URL、另有 mime_type/format/宽高），与 chat 图像模型共用。
    """
    fmt = str(obj.get("output_format") or "png").lower()
    mime = _IMAGE_MIME_BY_FORMAT.get(fmt, "image/png")
    items = obj.get("data") if isinstance(obj.get("data"), list) else []
    return [
        {"image_url": {"url": f"data:{mime};base64,{item['b64_json']}"}}
        for item in items
        if isinstance(item, dict) and item.get("b64_json")
    ]


async def _read_payload(request, kind: str) -> tuple[Optional[dict], Optional[Response]]:
    """解析 JSON（Codex 原生）或 multipart（标准 OpenAI SDK）。"""
    content_type = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in content_type:
        if kind != "edits":
            return None, _error("generations 只接受 JSON body", 415, "unsupported_media_type")
        return await _multipart_to_payload(request)

    raw = await request.body()
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None, _error("请求体不是合法 JSON", 400)
    if not isinstance(data, dict):
        return None, _error("请求体必须是 JSON 对象", 400)
    return data, None


async def _multipart_to_payload(request) -> tuple[Optional[dict], Optional[Response]]:
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        return None, _error(f"multipart 解析失败：{exc}", 400)

    payload: dict[str, Any] = {}
    for key in _MULTIPART_SCALARS:
        value = form.get(key)
        if value is None or value == "":
            continue
        if key in _MULTIPART_INTS:
            try:
                payload[key] = int(value)
            except (TypeError, ValueError):
                return None, _error(f"{key} 必须是整数", 400)
        else:
            payload[key] = value

    images: list[dict] = []
    for key in ("image", "image[]"):
        for item in form.getlist(key):
            if isinstance(item, str):
                images.append({"image_url": item})
                continue
            raw = await item.read()
            mime = item.content_type or "image/png"
            images.append({
                "image_url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
            })
    if not images:
        return None, _error("edits 需要至少一张输入图（image 字段）", 400)
    if form.get("markup"):
        markup = form.get("markup")
        if isinstance(markup, str):
            payload["markup"] = {"image_url": markup}
        else:
            raw = await markup.read()
            mime = markup.content_type or "image/png"
            payload["markup"] = {
                "image_url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
            }
    if form.get("mask"):
        return None, _error(
            "mask 暂不支持：Codex 原生 Images 契约没有 mask 字段；"
            "需要遮罩编辑请用 images:[{image_url}] 传合成图",
            400, "unsupported_parameter",
        )
    payload["images"] = images
    return payload, None


def _create_provider(protocol: str, config: dict):
    return create_provider(protocol, ProtocolContext(messages=[], tools=[]))


def _images_error(result) -> Optional[str]:
    """只有 429/5xx 触发候选切换；4xx 是请求本身的问题，原样回给客户端。

    注意：execute_call 对非空错误信息会写通道冷却，因此 400/401/403 不在这里返回消息。
    """
    try:
        status = int(result[0])
    except (IndexError, TypeError, ValueError):
        return "Images 上游返回了无效的 HTTP 结果"
    if status == 429 or status >= 500:
        return f"Images 上游 HTTP {status}"
    return None


def _log_outcome(*, rid: str, model: str, resolved: str, payload: dict, config: dict,
                 status: int, obj: dict, content: bytes, elapsed: float,
                 ttft: Optional[float] = None, upstream_url: str = "", error: str = "") -> None:
    leaf = (config or {}).get("_leaf_model") or resolved
    usage = _usage_from_images((obj or {}).get("usage")) if status < 400 else {}
    # 按上游 model_name 查价格表（2.6 与 2 同价；1-mini 用更便宜的独立费率）。
    # ChatGPT 订阅只是付费方式不同，按官方单价折算才能和 flux 等图像日志横向比较。
    cost = price_image_usage((obj or {}).get("usage") or {}, config.get("model_name") or "")
    ok = status < 400 and not error
    try:
        write_usage_log(
            model_name=model or resolved,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            ttft=ttft,
            elapsed_time=elapsed,
            tps=None,
            cost_usd=cost["total_usd"],
            cost_prompt_usd=cost["input_usd"],
            cost_completion_usd=cost["completion_usd"],
            request_id=rid,
            cache_read_tokens=usage.get("cache_read_tokens", 0),
            log_type="image_generation",
            leaf_model=leaf,
            status="ok" if ok else "error",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("images usage_log 写入失败: %s", exc)
    try:
        metas = _response_images(obj) if ok else []
        write_chat_log(
            request_id=rid,
            model=resolved,
            request_body=_sanitize_payload(payload),
            response_content=_response_summary(obj) if ok else "",
            response_usage=usage,
            response_images=metas or None,
            elapsed=elapsed,
            ttft=ttft,
            status="ok" if ok else "error",
            provider=config.get("protocol") or "openai-images",
            error_message=error or None,
            generation_id=next(
                (m.get("generation_id") for m in metas if m.get("generation_id")), None,
            ),
            leaf_model=leaf,
            requested_protocol="openai-images",
            leaf_protocol="openai-images",
            conversion_mode="native",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("images chat_log 写入失败: %s", exc)
    # 生成图片落 default.chat_images（Django 日志页「生成图片预览」按 request_id 读取）。
    if ok:
        try:
            save_generated_images(rid, _chat_style_images(obj))
        except Exception as exc:  # noqa: BLE001
            logger.warning("images chat_images 写入失败: %s", exc)
    try:
        write_raw_stream_log(
            provider="openai-images",
            model=resolved,
            upstream_url=upstream_url or (
                f"{(config.get('base_url') or '').rstrip('/')}"
                f"{(config.get('images_path') or '/images')}"
            ),
            request_body=_sanitize_payload(payload),
            status_code=status,
            raw_events=[{
                "status": status,
                "bytes": len(content),
                "keys": list(obj.keys()) if isinstance(obj, dict) else [],
                "images": _response_images(obj) if isinstance(obj, dict) else [],
                "usage": (obj or {}).get("usage"),
            }],
            error_message=error or "",
            request_id=rid,
            stream_type="images",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("images raw_stream_log 写入失败: %s", exc)


async def _handle(request, kind: str) -> Response:
    rid = gen_request_id()
    started = time.time()
    payload, err = await _read_payload(request, kind)
    if err is not None:
        return err
    assert payload is not None

    model = str(payload.get("model") or "").strip()
    alias_from = model if model in LEGACY_IMAGE_ALIASES else None
    try:
        validate_api_auth(request.headers.get("Authorization") or "", model)
    except ValueError as exc:
        return _error(str(exc), 401, "invalid_api_key", "authentication_error")
    if not model:
        return _error("缺少 model 字段", 400, "missing_required_parameter")
    if payload.get("stream"):
        return _error(
            "stream 暂不支持：Codex 原生 Images 调用是非流式单次请求",
            400, "unsupported_parameter",
        )
    if kind == "edits" and not payload.get("images"):
        return _error("edits 需要 images 字段（Codex 原生 JSON 契约）", 400)

    resolved = resolve_alias(model)
    if alias_from:
        logger.warning("images legacy alias: %s -> %s", alias_from, resolved)
    cfg = MODEL_CONFIGS.get(resolved)
    if not cfg:
        return _error(f"模型 {model} 不存在", 404, "model_not_found")
    if "image" not in output_modalities_of(resolved):
        return _error(f"模型 {resolved} 不是 Images 模型（output_modalities 需含 image）", 400,
                      "unsupported_model")

    leaf_cfg, protocol = resolve_and_merge(
        dict(cfg), lambda: None, requested_protocol="openai-images",
    )
    provider = create_provider(protocol, ProtocolContext(messages=[], tools=[]))
    lifecycle = RequestLifecycle(RequestContext(
        request_id=rid,
        model=resolved,
        route_model=model,
        requested_protocol="openai-images",
        client_surface="images",
        transport="http",
    ))
    executor = RequestExecutor(
        provider, leaf_cfg, leaf_cfg, _create_provider, lambda: None, lifecycle=lifecycle,
    )
    passthrough = {
        name: request.headers.get(name)
        for name in PASSTHROUGH_REQUEST_HEADERS
        if request.headers.get(name)
    }

    async def call(current_provider, current_config):
        body = dict(payload)
        body["model"] = current_config.get("model_name") or model
        return await as_images_provider(current_provider).image_call(
            current_config, kind, body, extra_headers=passthrough,
        )

    try:
        status, headers, content, _effective_payload, upstream_url, ttft = await executor.execute_call(
            call, model=resolved, error_from_result=_images_error,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = round(max(0.0, time.time() - started), 3)
        message = f"Images 上游请求失败：{exc}"
        logger.error("%s (model=%s)", message, resolved)
        lifecycle.finish(status="error", error=message, termination="error", elapsed=elapsed)
        record_metric(lifecycle.ctx)
        _log_outcome(rid=rid, model=model, resolved=resolved, payload=payload,
                     config=executor.current_config or leaf_cfg, status=502, obj={},
                     content=b"", elapsed=elapsed, error=message)
        return _error(message, 502, "upstream_error", "api_error")

    elapsed = round(max(0.0, time.time() - started), 3)
    active_cfg = executor.current_config or leaf_cfg
    try:
        obj = json.loads(content) if content else {}
    except (TypeError, ValueError):
        obj = {}
    ok = status < 400
    error_message = "" if ok else f"Images 上游 HTTP {status}"
    if ok:
        lifecycle.finish(status="ok", termination="completed", ttft=ttft,
                         usage=_usage_from_images((obj or {}).get("usage")),
                         elapsed=elapsed)
    else:
        lifecycle.finish(status="error", error=error_message, termination="error",
                         elapsed=elapsed)
    record_metric(lifecycle.ctx)
    _log_outcome(rid=rid, model=model, resolved=resolved, payload=payload,
                 config=active_cfg, status=status, obj=obj, content=content,
                 elapsed=elapsed, ttft=ttft, upstream_url=upstream_url,
                 error=error_message)

    response_headers = {"X-Request-Id": rid}
    if alias_from:
        response_headers["X-Image-Model-Alias"] = f"{alias_from} -> {resolved}"
    for name in PASSTHROUGH_RESPONSE_HEADERS:
        value = headers.get(name) or headers.get(name.title())
        if value:
            response_headers[name] = value
    media_type = headers.get("content-type") or headers.get("Content-Type") or "application/json"
    return Response(content, status_code=status, headers=response_headers,
                    media_type=media_type)


async def images_generations(request) -> Response:
    return await _handle(request, "generations")


async def images_edits(request) -> Response:
    return await _handle(request, "edits")
