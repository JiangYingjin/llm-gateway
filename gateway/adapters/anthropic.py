import json, logging
from starlette.responses import Response, StreamingResponse
from ..chat import ChatCompletions

logger = logging.getLogger(__name__)


async def anthropic_messages(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    body = await request.body()
    data = json.loads(body)
    auth = request.headers.get("Authorization", "")
    stream = data.get("stream", False)

    oai_messages = []
    system_prompt = data.get("system", "")
    if system_prompt:
        texts = [b.get("text", "") for b in system_prompt] if isinstance(system_prompt, list) else [system_prompt]
        system_prompt = "\n".join(t.strip() for t in texts if t)
        if system_prompt.strip():
            oai_messages.append({"role": "system", "content": system_prompt.strip()})

    for msg in data.get("messages", []):
        role, content = msg.get("role", ""), msg.get("content", "")
        if role == "assistant" and isinstance(content, list):
            content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        if role == "user" and isinstance(content, list):
            texts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        texts.append({"type": "text", "text": block.get("text", "")})
                    elif block.get("type") == "image":
                        src = block.get("source", {})
                        if src.get("type") == "base64":
                            texts.append({"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"}})
            content = texts if texts else " ".join(texts)
        if role == "user" and isinstance(content, str) and not content.strip():
            continue
        oai_messages.append({"role": role, "content": content})

    oai_body = {"model": data.get("model", "flash"), "messages": oai_messages, "stream": stream,
                "max_tokens": data.get("max_tokens", 8192), "user_id": data.get("user_id"),
                "use_memory": data.get("use_memory", False)}
    if "temperature" in data:
        oai_body["temperature"] = data["temperature"]
    if "stop_sequences" in data:
        oai_body["stop"] = data["stop_sequences"]

    try:
        cc = ChatCompletions.from_body(oai_body, auth)
    except ValueError as e:
        if "授权" in str(e) or "密钥" in str(e):
            return Response(str(e), status_code=401, media_type="text/plain; charset=utf-8")
        raise

    cc.stream = stream
    result = cc.process()
    if not stream:
        return _nonstream(result, data)
    return _stream(result)


def _nonstream(resp, orig_data):
    import json as _json
    oai = _json.loads(resp.body)
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content_text = msg.get("content") or ""
    usage = oai.get("usage", {})
    ant = {"id": oai.get("id", "msg_unknown"), "type": "message", "role": "assistant",
           "content": [{"type": "text", "text": content_text}],
           "model": orig_data.get("model", "unknown"),
           "stop_reason": "end_turn" if choice.get("finish_reason") == "stop" else "max_tokens",
           "stop_sequence": None,
           "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
    return Response(json.dumps(ant, ensure_ascii=False), media_type="application/json",
                    headers={"x-request-id": resp.headers.get("x-request-id", "")})


def _stream(resp):
    async def gen():
        async for raw in resp.body_iterator:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                return
            try:
                delta = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = delta.get("choices", [])
            if not choices:
                continue
            d = choices[0].get("delta", {})
            cp = d.get("content", "")
            if cp:
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta','index': 0,'delta': {'type': 'text_delta','text': cp}})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


async def anthropic_count_tokens(request):
    return Response(json.dumps({"input_tokens": 0}), media_type="application/json")
