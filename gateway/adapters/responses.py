from __future__ import annotations

import json, time, uuid
from starlette.responses import Response, StreamingResponse
from ..chat import ChatCompletions


async def openai_responses(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    auth = request.headers.get("Authorization", "")

    input_data = data.get("input", "")
    if isinstance(input_data, str):
        messages = [{"role": "user", "content": input_data}]
    elif isinstance(input_data, list):
        messages = _convert_input(input_data)
    else:
        messages = [{"role": "user", "content": str(input_data)}]

    instructions = data.get("instructions", "")
    if instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    oai_body = {"model": data.get("model", "flash"), "messages": messages,
                "stream": data.get("stream", False),
                "max_tokens": data.get("max_output_tokens", 8192)}
    for k in ("temperature", "tools", "tool_choice"):
        if k in data:
            oai_body[k] = data[k]

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = oai_body["stream"]
    result = cc.process()

    if not oai_body["stream"]:
        return _nonstream(result, data)
    return _stream(result)


def _convert_input(items):
    messages = []
    for item in items:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, list):
                texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "input_text"]
                content = "\n".join(texts)
            messages.append({"role": role, "content": content})
        else:
            messages.append({"role": "user", "content": str(item)})
    return messages


def _nonstream(resp, orig_data):
    oai = json.loads(resp.body)
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    usage = oai.get("usage", {})
    rid = f"resp_{uuid.uuid4().hex[:12]}"
    out = {"id": rid, "object": "response", "created": int(time.time()),
           "model": orig_data.get("model", "unknown"),
           "output": [{"type": "message", "id": f"msg_{uuid.uuid4().hex[:12]}", "role": "assistant",
                        "content": [{"type": "output_text", "text": content}]}],
           "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
    return Response(json.dumps(out, ensure_ascii=False), media_type="application/json; charset=utf-8")


def _stream(resp):
    async def gen():
        async for raw in resp.body_iterator:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                yield f"event: response.done\ndata: {json.dumps({'type': 'response.done'})}\n\n"
                return
            try:
                delta = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = delta.get("choices", [])
            if not choices:
                continue
            d = choices[0].get("delta", {})
            content = d.get("content", "")
            if content:
                yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': content})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
