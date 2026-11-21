"""OCR 适配器：把 DeepSeek 官方 OCR 端点接进网关。

对外面：
    POST /v1/ocr

入站两种编码：
- **multipart/form-data**：``file`` 必填，``purpose`` 可选（默认 text_recognition），
  ``model`` 可选（当前仅 deepseek-ocr）。
- **JSON**：``file_base64`` + ``file_name``，或 ``file_url``；同样支持 ``purpose``/``model``。

出站走 DeepSeek ``POST /v1/tools/ocr``（multipart，仅 file + purpose 两个字段，
其他字段上游会返回 400），按成功页数计费（$0.225/1000 页）。

与 chat 面的区别：OCR 不是对话接口，不参与模型路由与 failover；它只做
「文件 → 逐页文本」，因此单独成适配器，不塞进 chat_completions。
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
from typing import Optional

import httpx
from starlette.requests import Request
from starlette.responses import Response

from ..http_client import get_client
from ..secrets import DEEPSEEK_API_KEY, validate_api_auth

logger = logging.getLogger(__name__)

DEEPSEEK_OCR_URL = "https://api.deepseek.com/v1/tools/ocr"
MAX_FILE_BYTES = 100 * 1024 * 1024          # 上游上限 100 MiB
OCR_READ_TIMEOUT = 240.0                    # 上游总时长 180s，留出上传与回传余量
PURPOSES = {"text_recognition", "rich_layout_recognition"}
DEFAULT_PURPOSE = "text_recognition"


def _error(message: str, status: int, code: str = "invalid_request_error") -> Response:
    return Response(
        json.dumps({"error": {"message": message, "type": "invalid_request_error",
                              "code": code}}, ensure_ascii=False),
        status_code=status,
        media_type="application/json",
    )


def _guess_mime(filename: str, fallback: str = "application/octet-stream") -> str:
    return mimetypes.guess_type(filename)[0] or fallback


async def _read_input(request: Request) -> tuple[bytes, str, str, str]:
    """归一化入站请求 → (file_bytes, filename, purpose, model)。"""
    content_type = (request.headers.get("content-type") or "").lower()

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise ValueError("multipart 请求缺少 file 字段")
        data = await upload.read()
        filename = getattr(upload, "filename", None) or "upload.bin"
        purpose = str(form.get("purpose") or DEFAULT_PURPOSE)
        model = str(form.get("model") or "deepseek-ocr")
    else:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc
        if not isinstance(body, dict):
            raise ValueError("请求体必须是 JSON 对象")
        purpose = str(body.get("purpose") or DEFAULT_PURPOSE)
        model = str(body.get("model") or "deepseek-ocr")
        filename = str(body.get("file_name") or "upload.bin")
        if body.get("file_base64"):
            try:
                data = base64.b64decode(str(body["file_base64"]), validate=True)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"file_base64 解码失败：{exc}") from exc
        elif body.get("file_url"):
            # 允许 URL 输入，但只接受 http(s)；由本机直连拉取，避免客户端反复上传大文件。
            url = str(body["file_url"])
            if not url.startswith(("http://", "https://")):
                raise ValueError("file_url 必须是 http(s) 地址")
            client = get_client(proxy=None)
            resp = await client.get(url, timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True)
            if resp.status_code != 200:
                raise ValueError(f"下载 file_url 失败：HTTP {resp.status_code}")
            data = resp.content
            filename = url.rsplit("/", 1)[-1] or filename
        else:
            raise ValueError("JSON 请求需要 file_base64 或 file_url")

    if purpose not in PURPOSES:
        raise ValueError(f"purpose 只能是 {sorted(PURPOSES)}")
    if not data:
        raise ValueError("文件内容为空")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"文件超过 100 MiB 上限（{len(data)} bytes）")
    return data, filename, purpose, model


def _upstream_error(resp: httpx.Response) -> Response:
    """把上游错误映射成 OpenAI 风格错误体，尽量保留上游 code/message。"""
    status = resp.status_code
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        body = {"error": {"message": resp.text[:500]}}
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        message = err.get("message") or "上游 OCR 失败"
        code = err.get("code") or "upstream_error"
    else:
        message, code = "上游 OCR 失败", "upstream_error"
    return _error(message, status if 400 <= status < 600 else 502, code)


async def ocr(request: Request) -> Response:
    model = "deepseek-ocr"
    try:
        data, filename, purpose, model = await _read_input(request)
    except ValueError as exc:
        return _error(str(exc), 400)

    try:
        validate_api_auth(request.headers.get("Authorization") or "", model)
    except ValueError as exc:
        return _error(str(exc), 401, "invalid_api_key")

    if not DEEPSEEK_API_KEY:
        return _error("网关未配置 DeepSeek API Key", 503, "provider_unavailable")

    files = {"file": (filename, data, _guess_mime(filename))}
    form = {"purpose": purpose}
    client = get_client(proxy=None)  # DeepSeek 国内直连，不走 mihomo
    try:
        resp = await client.post(
            DEEPSEEK_OCR_URL,
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
            files=files,
            data=form,
            timeout=httpx.Timeout(30.0, read=OCR_READ_TIMEOUT),
        )
    except httpx.TimeoutException:
        return _error("上游 OCR 超时（>240s）", 504, "gateway_timeout_error")
    except httpx.HTTPError as exc:
        return _error(f"请求上游 OCR 失败：{exc}", 502, "upstream_error")

    if resp.status_code != 200:
        return _upstream_error(resp)

    try:
        payload = resp.json()
    except Exception:  # noqa: BLE001
        return _error("上游返回的不是 JSON", 502, "upstream_error")

    if isinstance(payload, dict) and payload.get("error"):
        return _upstream_error(resp) if resp.status_code != 200 else Response(
            json.dumps(payload, ensure_ascii=False), status_code=502, media_type="application/json")

    # 统一出口：补 model/provider，页数变化时便于调用方按页计费核对。
    payload.setdefault("model", model)
    payload.setdefault("provider", "deepseek")
    logger.info("ocr model=%s purpose=%s pages=%s bytes=%s",
                model, purpose, payload.get("page_count"), len(data))
    return Response(json.dumps(payload, ensure_ascii=False),
                    media_type="application/json")
