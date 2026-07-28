"""OpenAI Responses API 兼容层"""

from __future__ import annotations

import json
import time
import uuid

from starlette.responses import Response, StreamingResponse

from ..router import ChatCompletions


def _json_response(data: dict, status: int = 200) -> Response:
    return Response(json.dumps(data, ensure_ascii=False), status_code=status, media_type="application/json; charset=utf-8")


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
        messages = _convert_responses_input(input_data)
    else:
        messages = [{"role": "user", "content": str(input_data)}]

    instructions = data.get("instructions", "")
    if instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    model = data.get("model", "flash")
    stream = data.get("stream", False)

    oai_body = {"model": model, "messages": messages, "stream": stream, "max_tokens": data.get("max_output_tokens", 8192)}
    if "temperature" in data: oai_body["temperature"] = data["temperature"]
    if "tools" in data: oai_body["tools"] = data["tools"]
    if "tool_choice" in data: oai_body["tool_choice"] = data["tool_choice"]

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = stream
    result = cc.process()

    if not stream:
        return _nonstream_responses(result, data)
    return _stream_responses(result)


def _convert_responses_input(input_list: list) -> list:
    messages = []
    for item in input_list:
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


def _nonstream_responses(resp, orig_data):
    oai_resp = json.loads(resp.body)
    choice = (oai_resp.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    usage = oai_resp.get("usage", {})
    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    responses_resp = {
        "id": resp_id, "object": "response", "created": int(time.time()),
        "model": orig_data.get("model", "unknown"),
        "output": [{"type": "message", "id": f"msg_{uuid.uuid4().hex[:12]}", "role": "assistant",
                     "content": [{"type": "output_text", "text": content}]}],
        "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
    }
    return _json_response(responses_resp)


def _stream_responses(resp):
    async def generate():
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
            if not choices: continue
            d = choices[0].get("delta", {})
            content = d.get("content", "")
            if content:
                yield f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': content})}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")
