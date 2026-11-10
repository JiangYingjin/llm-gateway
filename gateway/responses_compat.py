"""Responses 兼容入口响应编码器。

将 Chat → Responses 的非流式/流式编码从 adapter 中抽离。
- encode_nonstream_response(): 将 ChatCompletions 的 HTTP body 编码为 Responses JSON。
- encode_stream_response(): 将 ChatCompletions 的 SSE 事件流编码为 Responses SSE 事件流。
"""

from __future__ import annotations
import json
import time
import uuid
from starlette.responses import Response, StreamingResponse
from .ir import chat_response_to_responses


def encode_nonstream_response(resp, orig_data: dict) -> Response:
    oai = json.loads(resp.body)
    out = chat_response_to_responses(oai, orig_data.get("model", "unknown"))
    return Response(json.dumps(out, ensure_ascii=False), media_type="application/json; charset=utf-8")


def encode_stream_response(resp, model: str = "unknown") -> StreamingResponse:
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    reasoning_id = f"rs_{uuid.uuid4().hex[:12]}"
    created_at = int(time.time())

    async def gen():
        nonlocal resp_id, msg_id, reasoning_id
        tool_calls: dict = {}  # key = tool_call index（OpenAI 流式规范：后续分片只带 index）
        text_parts = []
        reasoning_parts = []
        reasoning_started = False
        final_usage = {}
        # 事件结构必须满足 OpenAI Responses schema（ZCode/AI SDK 用严格 Zod 校验）：
        # 缺字段的事件会被静默降级为 unknown_chunk，表现为「只看到思考、无工具调用/正文」。
        yield f"event: response.created\ndata: {json.dumps({'type': 'response.created','response': {'id': resp_id,'object': 'response','created_at': created_at,'model': model,'status': 'in_progress'}}, ensure_ascii=False)}\n\n"
        yield f"event: response.in_progress\ndata: {json.dumps({'type': 'response.in_progress','response': {'id': resp_id}})}\n\n"
        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': 0,'item': {'id': msg_id,'type': 'message','role': 'assistant','content': []}})}\n\n"
        yield f"event: response.content_part.added\ndata: {json.dumps({'type': 'response.content_part.added','output_index': 0,'content_index': 0,'part': {'type': 'output_text'}})}\n\n"

        async for raw in resp.body_iterator:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                response_usage = {
                    "input_tokens": final_usage.get("prompt_tokens", 0),
                    "output_tokens": final_usage.get("completion_tokens", 0),
                    "total_tokens": final_usage.get("prompt_tokens", 0) + final_usage.get("completion_tokens", 0),
                    "input_tokens_details": {"cached_tokens": final_usage.get("cache_read_tokens", 0)},
                }
                output = []
                text = "".join(text_parts)
                if text:
                    output.append({"type": "message", "id": msg_id, "role": "assistant",
                                   "content": [{"type": "output_text", "text": text}]})
                if reasoning_started:
                    reasoning_text = "".join(reasoning_parts)
                    reasoning_item = {"type": "reasoning", "id": reasoning_id,
                                      "summary": [{"type": "summary_text", "text": reasoning_text}],
                                      "status": "completed"}
                    output.append(reasoning_item)
                    yield f"event: response.reasoning_summary_text.done\ndata: {json.dumps({'type': 'response.reasoning_summary_text.done','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'text': reasoning_text})}\n\n"
                    yield f"event: response.reasoning_summary_part.done\ndata: {json.dumps({'type': 'response.reasoning_summary_part.done','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'part': {'type': 'summary_text','text': reasoning_text}})}\n\n"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': 1,'item': reasoning_item})}\n\n"
                output.extend({k: v for k, v in item.items() if not k.startswith("_")}
                              for item in tool_calls.values())
                yield f"event: response.output_text.done\ndata: {json.dumps({'type': 'response.output_text.done','output_index': 0,'content_index': 0,'item_id': msg_id,'text': text})}\n\n"
                yield f"event: response.content_part.done\ndata: {json.dumps({'type': 'response.content_part.done','output_index': 0,'content_index': 0,'part': {'type': 'output_text','text': text}})}\n\n"
                if text:
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': 0,'item': output[0]})}\n\n"
                for output_index, item in enumerate(tool_calls.values(), start=2 if reasoning_started else 1):
                    clean = {k: v for k, v in item.items() if not k.startswith("_")}
                    # Responses schema 要求 function_call 完成项带 status=completed。
                    clean["status"] = "completed"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': output_index,'item': clean}, ensure_ascii=False)}\n\n"
                yield f"event: response.completed\ndata: {json.dumps({'type': 'response.completed','response': {'id': resp_id, 'usage': response_usage, 'output': output}})}\n\n"
                return
            try:
                delta = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = delta.get("choices", [])
            if not choices:
                continue
            if delta.get("usage"):
                final_usage = delta["usage"]
            d = choices[0].get("delta", {})
            reasoning = d.get("reasoning_content") or d.get("reasoning") or ""
            if reasoning:
                if not reasoning_started:
                    reasoning_started = True
                    yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': 1,'item': {'id': reasoning_id,'type': 'reasoning','summary': [],'status': 'in_progress'}})}\n\n"
                    yield f"event: response.reasoning_summary_part.added\ndata: {json.dumps({'type': 'response.reasoning_summary_part.added','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'part': {'type': 'summary_text'}})}\n\n"
                reasoning = str(reasoning)
                reasoning_parts.append(reasoning)
                yield f"event: response.reasoning_summary_text.delta\ndata: {json.dumps({'type': 'response.reasoning_summary_text.delta','item_id': reasoning_id,'output_index': 1,'summary_index': 0,'delta': reasoning})}\n\n"
            content = d.get("content", "")
            if content:
                text_parts.append(content)
                yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta','output_index': 0,'content_index': 0,'item_id': msg_id,'delta': content})}\n\n"

            tc = d.get("tool_calls")
            if tc:
                for t in tc:
                    # OpenAI 流式规范：首个分片带 id/name，后续仅带 index + arguments 分片。
                    # 必须按 index 聚合；按 id 聚合会因后续分片无 id 而给每个参数分片新建
                    # function_call（2026-09-14 实测致 Codex 历史碎裂 → DeepSeek "No tool output"）。
                    idx = t.get("index", 0)
                    fn = t.get("function") or {}
                    item = tool_calls.get(idx)
                    if item is None:
                        real_id = t.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                        item = {'type': 'function_call', 'id': real_id, 'call_id': real_id,
                                'name': fn.get('name', '') or '', 'arguments': '',
                                '_synth_id': not bool(t.get("id"))}
                        tool_calls[idx] = item
                        tool_output_index = idx + (2 if reasoning_started else 1)
                        # arguments/status 是 Responses schema 的必需字段；缺失时客户端
                        # 会丢弃该 output_item.added，后续参数分片也无从归属。
                        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': tool_output_index,'item': {'type': 'function_call','id': real_id,'call_id': real_id,'name': item['name'],'arguments': '','status': 'in_progress'}}, ensure_ascii=False)}\n\n"
                    else:
                        # 极少数上游首个分片不带 id：后续补到时替换合成 id（保持稳定聚合）
                        if t.get("id") and item.get("_synth_id"):
                            item['id'] = item['call_id'] = t["id"]
                            item['_synth_id'] = False
                        if fn.get('name') and not item['name']:
                            item['name'] = fn['name']
                    args = fn.get("arguments", "")
                    if args:
                        item["arguments"] += args
                        tool_output_index = idx + (2 if reasoning_started else 1)
                        yield f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta','item_id': item['id'],'output_index': tool_output_index,'delta': args})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
