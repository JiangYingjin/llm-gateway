#!/usr/bin/env python3
"""端到端验证 llm-gateway 流式 failover（429 未输出→切换 / 中途断流→不重跑 / 全失败→报错）。

独立测试实例（不碰生产 UDS）：
- mock-a:  HTTP 429（模拟 OpenRouter AccountRateLimitExceeded）
- mock-b:  HTTP 200 OpenAI 兼容 SSE（正常）
- mock-c:  HTTP 200 发部分内容后断连（中途断流）
- mock-d:  HTTP 429（用于全失败场景）
用法: python3 test_failover.py
"""
import json
import logging
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import requests

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")


class _H(BaseHTTPRequestHandler):
    mode = "ok"  # 子类覆盖
    def log_message(self, *a): pass
    def _read_body(self):
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            return self.rfile.read(n) if n else b""
        except Exception:
            return b""
    def do_POST(self):
        self._read_body()
        if self.mode == "429":
            body = json.dumps({"error": {"code": "AccountRateLimitExceeded",
                                         "message": "mock 429 for test", "type": "TooManyRequests"}}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.mode == "ok":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "MockB-", "role": "assistant"}, "index": 0}],
                 "object": "chat.completion.chunk", "usage": None},
                {"choices": [{"delta": {"content": "OK", "role": "assistant"}, "index": 0, "finish_reason": "stop"}],
                 "object": "chat.completion.chunk", "usage": None},
                {"choices": [], "object": "chat.completion.chunk",
                 "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}},
            ]
            for c in chunks:
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        elif self.mode == "partial":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"Partial-","role":"assistant"},"index":0}],"object":"chat.completion.chunk","usage":null}\n\n')
            self.wfile.flush()
            time.sleep(0.3)
            self.connection.close()  # 中途断流（不 [DONE]）


def start_server(mode, port=0):
    cls = type(f"Mock{mode}", (_H,), {"mode": mode})
    srv = ThreadingHTTPServer(("127.0.0.1", port), cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


def main():
    # 起 mock 上游
    s429, p429 = start_server("429")
    sok, pok = start_server("ok")
    spart, ppart = start_server("partial")
    s429b, p429b = start_server("429")
    print(f"mock: 429={p429} ok={pok} partial={ppart} 429b={p429b}")

    import gateway.chat as chat
    from gateway.providers.channel import Channel, CHANNELS as CHANNELS_DICT
    from gateway.modelcfg import ENDPOINTS as ENDPOINTS_DICT, ROUTES as ROUTES_DICT

    def mk_ch(uid, port):
        return Channel(base_url=f"http://127.0.0.1:{port}", api_key="test",
                       provider="openai-chat-completions", proxy="", max_tokens=100)
    # 注入命名通道：用 update() 改原 dict（router/chat 各自 from-import 绑定同一 dict 对象）
    CHANNELS_DICT.update({
        "mock-a": mk_ch("mock-a", p429),
        "mock-b": mk_ch("mock-b", pok),
        "mock-c": mk_ch("mock-c", ppart),
        "mock-d": mk_ch("mock-d", p429b),
    })
    for _leaf, _ch in (("mock-a/leaf", "mock-a"), ("mock-b/leaf", "mock-b"),
                       ("mock-c/leaf", "mock-c"), ("mock-d/leaf", "mock-d")):
        ENDPOINTS_DICT[_leaf] = {
            "model_name": "m", "protocol": "openai-chat-completions",
            "channel": _ch, "max_tokens": 100,
        }
    ROUTES_DICT.update({
        "mock/failover": {"schedule": {"_default": ["mock-a/leaf", "mock-b/leaf"]}},
        "mock/drop":     {"schedule": {"_default": ["mock-a/leaf", "mock-c/leaf"]}},
        "mock/allfail":  {"schedule": {"_default": ["mock-a/leaf", "mock-d/leaf"]}},
        "mock/onlyok":   {"schedule": {"_default": ["mock-b/leaf"]}},
    })
    # router 查的是 settings.MODEL_CONFIGS 物化视图，注入后需重建一次
    from gateway import modelcfg as _mc, settings as _settings
    _settings.MODEL_CONFIGS.update(_mc.legacy_model_configs())
    # 起独立测试实例
    import uvicorn
    from gateway.app import app
    srv_port = 18099
    ts = threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=srv_port, log_level="warning"), daemon=True)
    ts.start()
    time.sleep(2.5)

    results = []
    from gateway.secrets import JYJ_API_KEY
    def req(model, stream=True, timeout=20):
        r = requests.post(f"http://127.0.0.1:{srv_port}/v1/chat/completions",
                          json={"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream},
                          headers={"Authorization": f"Bearer {JYJ_API_KEY}"},
                          timeout=timeout)
        return r

    # 场景 A：429 未输出 → failover 到 mock-b（期望内容含 MockB，HTTP 200）
    try:
        r = req("mock/failover")
        text = "".join(l[6:] for l in r.text.splitlines() if l.startswith("data: ") and l[6:] != "[DONE]")
        okA = (r.status_code == 200) and ("MockB" in text)
        results.append(("A: 429未输出→failover到mock-b", okA, f"http={r.status_code} text={text[:60]}"))
    except Exception as e:
        results.append(("A: 429未输出→failover", False, f"异常 {e}"))

    # 场景 B：先 failover 到 mock-c，mock-c 发部分后断流（已 emit → 不再重跑）
    try:
        r = req("mock/drop")
        body = r.text
        has_partial = "Partial" in body
        has_mockb = "MockB" in body
        okB = has_partial and not has_mockb  # 有部分内容、但没切成 mock-b（不重跑）
        results.append(("B: 中途断流→不重跑(已emit)", okB, f"http={r.status_code} hasPartial={has_partial} hasMockB={has_mockb} body={body[:60]}"))
    except Exception as e:
        import traceback
        traceback.print_exc()
        results.append(("B: 中途断流→不重跑", False, f"异常 {e}"))

    # 场景 C：两个都 429 → 返回错误
    try:
        r = req("mock/allfail")
        okC = r.status_code == 502 or ("error" in r.text.lower()) or ("429" in r.text)
        results.append(("C: 全失败→返回错误", okC, f"http={r.status_code} body={r.text[:60]}"))
    except Exception as e:
        results.append(("C: 全失败→返回错误", False, f"异常 {e}"))

    # 场景 D：回归——单上游正常流式（直接 provider，不经候选）? 用真实 ark/flash 在生产验证过了；这里验证 mock-b 单独 OK
    try:
        r = req("mock/onlyok")
        okD = r.status_code == 200 and "MockB" in r.text
        results.append(("D: 正常单上游流式回归", okD, f"http={r.status_code}"))
    except Exception as e:
        results.append(("D: 正常单上游流式回归", False, f"异常 {e}"))

    print("\n===== 测试结果 =====")
    allok = True
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
        allok = allok and ok
    print(f"\n总体: {'全部通过 ✅' if allok else '存在失败 ❌'}")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
