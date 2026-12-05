#!/usr/bin/env python3
"""mock WS 上游 + 网关协议层：验证三轮增量续聊真实生效（第2/3轮带 previous_response_id + 仅增量 input）。"""
import asyncio, json, sys, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import websockets, sys
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from gateway.providers.context import ProtocolContext
from gateway.providers.openai_responses import OpenAIResponsesProtocol, WS_STATS, WS_STATS

RECEIVED = []  # 收到的 request body（断言用）

async def codex_mock(ws):
    n = 0
    try:
        async for msg in ws:
            req = json.loads(msg)
            body = {k: v for k, v in req.items() if k != "type"}
            RECEIVED.append(body)
            n += 1
            await ws.send(json.dumps({"type": "response.output_text.delta", "delta": f"resp{n}_"}))
            await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "text"}))
            await ws.send(json.dumps({
                "type": "response.completed",
                "response": {"id": f"resp_{n}", "status": "completed",
                             "usage": {"input_tokens": 10, "output_tokens": 3,
                                       "input_tokens_details": {"cached_tokens": 1}}},
            }))
    except websockets.ConnectionClosed:
        pass


ROUNDS = ["请记住：字母 A 代表数字 1738。", "字母 A 代表哪个数字？只回答数字。", "字母 A 代表的数字加上 6 等于多少？只回答数字。"]
SESSION = "mock-sess-" + str(uuid.uuid4())[:8]


async def main():
    srv = await websockets.serve(codex_mock, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    cfg = {"base_url": f"ws://127.0.0.1:{port}", "api_key": "x", "model_name": "gpt-5.6-luna",
           "transport": "auto", "path": "/codex/responses", "oauth_provider": "openai-codex",
           "store": False}
    # 覆盖 oauth headers（mock 不需要真 token），但保留 oauth_provider 走 WS 路径。
    # 凭证层已改为 CodexCredentialProvider（每次直读 auth.json、不缓存不刷新），
    # 故此处替换它的 auth_headers 而不是已移除的 OAuthRefreshProvider。
    import gateway.credentials as cred_mod
    orig = cred_mod.CodexCredentialProvider.auth_headers
    cred_mod.CodexCredentialProvider.auth_headers = lambda self, config: {
        "Authorization": "Bearer test", "chatgpt-account-id": "acct_mock", "originator": "pi"}
    try:
        answers = []
        for i, prompt in enumerate(ROUNDS):
            msgs = [{"role": "user", "content": prompt}]
            if i > 0:
                msgs = []
                for j in range(i + 1):
                    msgs.append({"role": "user", "content": ROUNDS[j]})
                    if j < i:
                        msgs.append({"role": "assistant", "content": answers[j]})
            ctx = ProtocolContext(messages=msgs, tools=[], tool_choice="auto", session=SESSION)
            p = OpenAIResponsesProtocol(ctx)
            text = []
            async for ev in p.generate(cfg):
                if ev.kind.value == "text_delta" and ev.payload:
                    text.append(str(ev.payload))
                if ev.kind.value == "done":
                    break
            answers.append("".join(text))
            from gateway.providers.ws_transport import WS_POOL
        for i, b in enumerate(RECEIVED):
            print(f"R{i+1} prev={b.get('previous_response_id')} input_len={len(b.get('input',[]))} input={json.dumps(b.get('input',[]),ensure_ascii=False)[:90]}")
        print("answers:", [a.strip() for a in answers])
        print("WS_STATS:", WS_STATS)
        ok = (RECEIVED[1].get("previous_response_id") == "resp_1"
              and RECEIVED[2].get("previous_response_id") == "resp_2"
              and len(RECEIVED[1]["input"]) == 1 and len(RECEIVED[2]["input"]) == 1)
        print(f"PASS 端到端增量（R2/R3 仅增量 input + previous_response_id）: {ok}")
        assert ok, f"增量未生效: {RECEIVED}"
    finally:
        cred_mod.CodexCredentialProvider.auth_headers = orig
        srv.close()
        await srv.wait_closed()


asyncio.run(main())