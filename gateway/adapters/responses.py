"""OpenAI Responses API 代理 — 完整 SSE 协议"""

from __future__ import annotations
import json, time, uuid
from starlette.responses import Response, StreamingResponse
from ..chat import ChatCompletions
from ..messages import build_openai_compatible_messages


async def openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    auth = request.headers.get("Authorization", "")

    input_data = data.get("input")
    if input_data is None or input_data == [] or input_data == "":
        input_data = data.get("prompt")
    if input_data is None:
        input_data = data.get("conversation")
    if isinstance(input_data, str):
        messages = [{"role": "user", "content": input_data}]
    elif isinstance(input_data, list):
        messages = _convert_input(input_data)
    elif input_data is None:
        messages = []
    else:
        messages = [{"role": "user", "content": str(input_data)}]

    instructions = data.get("instructions", "")
    if instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    model = data.get("model", "flash")
    stream = data.get("stream", False)
    oai_body = {"model": model, "messages": messages, "stream": stream,
                "max_tokens": data.get("max_output_tokens", 8192)}
    for k in ("temperature", "tool_choice"):
        if k in data:
            oai_body[k] = data[k]
    tools = data.get("tools", [])
    if tools:
        filtered = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") in ("function", "code_interpreter", "file_search", "web_search"):
                if t["type"] == "function":
                    fn = dict(t.get("function", {}))
                    if "name" not in fn and "name" in t:
                        fn["name"] = t["name"]
                    if "description" not in fn and "description" in t:
                        fn["description"] = t["description"]
                    if "parameters" not in fn and "parameters" in t:
                        fn["parameters"] = t["parameters"]
                    filtered.append({"type": "function", "function": fn})
                else:
                    filtered.append(t)
        if filtered:
            oai_body["tools"] = filtered

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = stream
    result = await cc.process()
    if not stream:
        return _nonstream(result, data)
    return _stream(result)


def _convert_input(items):
    messages = []
    for item in items:
        if isinstance(item, dict):
            typ = item.get("type", "message")
            role = item.get("role", "assistant" if typ == "function_call" else "user")
            content = item.get("content", "")
            if typ == "function_call":
                fn_name = item.get("name", "")
                fn_args = item.get("arguments", "{}")
                messages.append({"role": "assistant", "content": "",
                                 "tool_calls": [{"id": item.get("call_id", f"call_{uuid.uuid4().hex[:12]}"),
                                                 "type": "function",
                                                 "function": {"name": fn_name, "arguments": fn_args}}]})
            elif typ == "function_call_output":
                messages.append({"role": "tool", "content": str(content),
                                 "tool_call_id": item.get("call_id", "")})
            elif isinstance(content, list):
                texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "input_text"]
                messages.append({"role": role, "content": "\n".join(texts)})
            else:
                messages.append({"role": role, "content": str(content) if content else ""})
        else:
            messages.append({"role": "user", "content": str(item)})
    return messages


def _nonstream(resp, orig_data):
    oai = json.loads(resp.body)
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    tc = msg.get("tool_calls")
    usage = oai.get("usage", {})
    rid = f"resp_{uuid.uuid4().hex[:12]}"
    response_usage = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
        "input_tokens_details": {"cached_tokens": usage.get("cache_read_tokens", 0)},
    }
    if usage.get("completion_tokens_details"):
        response_usage["output_tokens_details"] = usage["completion_tokens_details"]
    if usage.get("cost_details"):
        response_usage["cost_details"] = usage["cost_details"]
    out = {"id": rid, "object": "response", "created": int(time.time()),
           "model": orig_data.get("model", "unknown"), "usage": response_usage}
    output = []
    if content:
        output.append({"type": "message", "id": f"msg_{uuid.uuid4().hex[:12]}", "role": "assistant",
                        "content": [{"type": "output_text", "text": content}]})
    if tc:
        for t in tc:
            fn = t.get("function", {})
            output.append({"type": "function_call", "id": t.get("id", ""), "call_id": t.get("id", ""),
                           "name": fn.get("name", ""), "arguments": fn.get("arguments", "{}")})
    out["output"] = output
    return Response(json.dumps(out, ensure_ascii=False), media_type="application/json; charset=utf-8")


def _stream(resp):
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    msg_id = f"msg_{uuid.uuid4().hex[:12]}"

    async def gen():
        nonlocal resp_id, msg_id
        tool_call_ids = set()
        tool_calls = {}
        text_parts = []
        final_usage = {}
        yield f"event: response.created\ndata: {json.dumps({'type': 'response.created','response': {'id': resp_id,'object': 'response'}})}\n\n"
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
                output.extend(tool_calls.values())
                yield f"event: response.output_text.done\ndata: {json.dumps({'type': 'response.output_text.done','output_index': 0,'content_index': 0})}\n\n"
                yield f"event: response.content_part.done\ndata: {json.dumps({'type': 'response.content_part.done','output_index': 0,'content_index': 0,'part': {'type': 'output_text','text': text}})}\n\n"
                if text:
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': 0,'item': output[0]})}\n\n"
                for output_index, item in enumerate(tool_calls.values(), start=1):
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done','output_index': output_index,'item': item})}\n\n"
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
            content = d.get("content", "")
            if content:
                text_parts.append(content)
                yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta','delta': content})}\n\n"

            tc = d.get("tool_calls")
            if tc:
                for t in tc:
                    fn = t.get("function", {})
                    call_id = t.get("id", f"call_{uuid.uuid4().hex[:12]}")
                    if call_id not in tool_call_ids:
                        tool_call_ids.add(call_id)
                        tool_calls[call_id] = {'type': 'function_call','id': call_id,'call_id': call_id,
                                               'name': fn.get('name',''),'arguments': ''}
                        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added','output_index': 0,'item': {'type': 'function_call','id': call_id,'call_id': call_id,'name': fn.get('name','')}})}\n\n"
                    args = fn.get("arguments", "")
                    if args:
                        tool_calls[call_id]["arguments"] += args
                        yield f"event: response.function_call_arguments.delta\ndata: {json.dumps({'type': 'response.function_call_arguments.delta','delta': args})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
