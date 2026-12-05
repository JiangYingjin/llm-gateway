#!/usr/bin/env python3
"""验证 openai_responses 事件化重构（PROP-080 Step 1）后行为不变。

起 mock Responses 上游（SSE 含 content delta + tool call + completed），
用 OpenAIResponsesProtocol.generate() 消费，断言产出三元组序列与预期一致。
"""
import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        self.rfile.read(n)
        events = [
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.output_text.delta", "delta": " world"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "summary_index": 0, "delta": "First"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "summary_index": 1, "delta": "Second"},
            {"type": "response.output_item.added",
             "item": {"type": "function_call", "id": "call_1", "name": "get_weather"}},
            {"type": "response.function_call_arguments.delta", "delta": '{"city":"'},
            {"type": "response.function_call_arguments.delta", "delta": 'Beijing"}'},
            {"type": "response.completed",
             "response": {"id": "resp_abc", "status": "completed",
                          "usage": {"input_tokens": 10, "output_tokens": 5,
                                    "input_tokens_details": {"cached_tokens": 2},
                                    "output_tokens_details": {"reasoning_tokens": 3}}}},
        ]
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


def start_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


async def main():
    srv, port = start_server()
    try:
        from gateway.providers.openai_responses import OpenAIResponsesProtocol

        config = {
            "base_url": f"http://127.0.0.1:{port}",
            "api_key": "test",
            "model_name": "gpt-5.6-luna",
            "max_tokens": 8192,
            "pricing": None,
        }
        from gateway.providers.context import ProtocolContext
        proto = OpenAIResponsesProtocol(ProtocolContext(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather",
                                                     "parameters": {"type": "object", "properties": {}}}}],
            tool_choice="auto",
        ))
        chunks = []
        # P2b：协议直产事件流，经 aiter_event_chunks 转回三元组断言（验证映射等价）
        from gateway.events import aiter_event_chunks
        async for ch in aiter_event_chunks(proto.generate(config)):
            chunks.append(ch)

        print(f"共 {len(chunks)} 个三元组：")
        for i, (value, typ, usage) in enumerate(chunks):
            print(f"  [{i}] type={typ} value={json.dumps(value, ensure_ascii=False)[:70]} usage={usage and {k: usage[k] for k in ('prompt_tokens','completion_tokens','cache_read_tokens','input_tokens','cost') if k in usage}}")

        # 断言（语义查找，容忍空 content 哨兵帧的位置：P2b 直产事件流新增空帧，aiter 转回时会多一帧）
        types = [c[1] for c in chunks]
        assert types[0] == "content" and chunks[0][0] == "Hello", types
        assert chunks[1][0] == " world", chunks[1]
        reasoning = [c for c in chunks if c[1] == "reasoning"]
        assert [c[0] for c in reasoning] == ["First", "\n\n", "Second"], reasoning
        # tool_call_delta 三帧（首帧 name + 两个 arguments 增量）
        delta_idx = [i for i, t in enumerate(types) if t == "tool_call_delta"]
        assert len(delta_idx) == 3, types
        assert chunks[delta_idx[0]][0]["function"]["name"] == "get_weather", chunks[delta_idx[0]]
        assert chunks[delta_idx[1]][0]["function"]["arguments"] == '{"city":"', chunks[delta_idx[1]]
        assert chunks[delta_idx[2]][0]["function"]["arguments"] == 'Beijing"}', chunks[delta_idx[2]]
        # 结尾打包：tool_calls 完整 + generation_id + 空 content（final usage）
        tc_idx = types.index("tool_calls")
        tool_calls_chunk = chunks[tc_idx]
        assert tool_calls_chunk[0][0]["function"] == {"name": "get_weather", "arguments": '{"city":"Beijing"}'}, tool_calls_chunk
        gid_idx = types.index("generation_id")
        assert chunks[gid_idx][0] == "resp_abc", chunks[gid_idx]
        # final usage 挂在最后帧（空 content，可能不止一个空帧，取最后一个 content）
        last_content = [i for i, t in enumerate(types) if t == "content"][-1]
        fin = chunks[last_content][2] or {}
        assert fin.get("prompt_tokens") == 10 and fin.get("completion_tokens") == 5, fin
        assert fin.get("cache_read_tokens") == 2, fin
        assert fin.get("completion_tokens_details", {}).get("reasoning_tokens") == 3, fin
        print("\n✅ 全部断言通过：事件化重构行为与旧协议一致")
    finally:
        srv.shutdown()


asyncio.run(main())
