"""请求体压缩：200k token 请求的 TTFT 主要花在「上传」上（2026-11-16）。

2026-11-17 起优先 zstd（OpenRouter 实测接受），zstd 不可用时回退 gzip L1。
"""
import gzip
import json

import pytest

from gateway.providers import transport
from gateway.providers.transport import TransportRequest, UpstreamHTTPError, maybe_gzip_request

URL = "https://openrouter.ai/api/v1/chat/completions"
BIG = {"messages": [{"role": "user", "content": "x" * 200_000}]}


def _plain(payload, url=URL, headers=None, body=None):
    return TransportRequest(url, headers or {"Content-Type": "application/json"}, payload, body)


def _decompress(out):
    enc = out.headers["Content-Encoding"]
    if enc == "zstd":
        return transport.zstd.ZstdDecompressor().decompress(out.body)
    assert enc == "gzip"
    return gzip.decompress(out.body)


def test_large_payload_is_compressed():
    out = maybe_gzip_request(_plain(BIG))

    assert out.headers["Content-Encoding"] in ("zstd", "gzip")
    assert out.body is not None and len(out.body) < len(json.dumps(BIG))
    assert json.loads(_decompress(out)) == BIG


def test_medium_payload_above_1kb_is_compressed():
    # 阈值 1KB：普通几轮对话的请求体（几 KB）也应压缩
    medium = {"messages": [{"role": "user", "content": "x" * 2000}]}
    out = maybe_gzip_request(_plain(medium))
    assert out.headers["Content-Encoding"] in ("zstd", "gzip")
    assert json.loads(_decompress(out)) == medium


def test_small_payload_untouched():
    small = {"messages": [{"role": "user", "content": "hi"}]}
    out = maybe_gzip_request(_plain(small))

    assert out is not None and out.body is None
    assert "Content-Encoding" not in out.headers


def test_other_hosts_untouched():
    out = maybe_gzip_request(_plain(BIG, url="https://ark.cn-beijing.volces.com/api/v3/chat/completions"))
    assert out.body is None
    assert "Content-Encoding" not in out.headers


def test_lookalike_host_not_matched():
    out = maybe_gzip_request(_plain(BIG, url="https://evil-openrouter.ai/x"))
    assert out.body is None


def test_subdomain_matched():
    out = maybe_gzip_request(_plain(BIG, url="https://api.openrouter.ai/x"))
    assert out.headers["Content-Encoding"] in ("zstd", "gzip")


def test_existing_content_encoding_not_overwritten():
    out = maybe_gzip_request(
        _plain(BIG, headers={"Content-Type": "application/json", "Content-Encoding": "zstd"})
    )
    assert out.headers["Content-Encoding"] == "zstd"
    assert out.body is None


def test_raw_body_is_compressed_too():
    raw = b'{"messages":[{"role":"user","content":"' + b"y" * 100_000 + b'"}]}'
    out = maybe_gzip_request(_plain(None, body=raw))

    assert out.headers["Content-Encoding"] in ("zstd", "gzip")
    assert _decompress(out) == raw


def test_env_switch_disables(monkeypatch):
    monkeypatch.setattr(transport, "_REQUEST_COMPRESS_ENABLED", False)
    out = maybe_gzip_request(_plain(BIG))
    assert out.body is None


def test_zstd_can_be_disabled(monkeypatch):
    monkeypatch.setattr(transport, "_REQUEST_ZSTD_ENABLED", False)
    out = maybe_gzip_request(_plain(BIG))
    assert out.headers["Content-Encoding"] == "gzip"
    assert json.loads(gzip.decompress(out.body)) == BIG


@pytest.mark.parametrize("host", ["openrouter.ai", "some.other.host"])
def test_allowlist_is_configurable(monkeypatch, host):
    monkeypatch.setattr(transport, "_REQUEST_GZIP_HOSTS", (host,))
    out = maybe_gzip_request(_plain(BIG, url=f"https://{host}/v1/chat/completions"))
    assert out.headers["Content-Encoding"] in ("zstd", "gzip")


COMPRESSED_LIMIT = 8 * 1024 * 1024


def _raw(size: int, url: str = URL) -> TransportRequest:
    return TransportRequest(url, {"Content-Type": "application/json"}, None, b"x" * size)


def test_body_at_compressed_limit_is_compressed():
    out = maybe_gzip_request(_raw(COMPRESSED_LIMIT))
    assert out.headers.get("Content-Encoding") in ("zstd", "gzip")
    assert out.body is not None and len(out.body) < COMPRESSED_LIMIT


def test_body_over_compressed_limit_goes_identity():
    # OpenRouter 压缩请求解压后 >8388608 会 413；必须改走 identity。
    raw = _raw(COMPRESSED_LIMIT + 1)
    out = maybe_gzip_request(raw)
    assert out is raw
    assert "Content-Encoding" not in out.headers


def test_large_body_well_over_limit_goes_identity():
    raw = _raw(30 * 1024 * 1024)
    out = maybe_gzip_request(raw)
    assert out is raw
    assert "Content-Encoding" not in out.headers


def test_limit_is_host_specific(monkeypatch):
    # 其它 host 没有该解压上限：超过 8MiB 仍按原策略压缩。
    monkeypatch.setattr(transport, "_REQUEST_GZIP_HOSTS", ("example.com",))
    out = maybe_gzip_request(_raw(COMPRESSED_LIMIT + 1, url="https://example.com/v1/chat/completions"))
    assert out.headers.get("Content-Encoding") in ("zstd", "gzip")


def test_body_over_raw_limit_raises_local_413():
    # >30MiB 本地直接 413，避免先上传再吃前端 HTML 413。
    with pytest.raises(UpstreamHTTPError) as exc_info:
        maybe_gzip_request(_raw(30 * 1024 * 1024 + 1))
    assert exc_info.value.status == 413
    assert "未压缩上限" in exc_info.value.body
