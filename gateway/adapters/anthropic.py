"""Anthropic Messages API 代理 — 完整 SSE 协议"""

import json, logging
from google import genai
from starlette.responses import JSONResponse, Response, StreamingResponse
from ..chat import ChatCompletions
from ..messages import build_gemini_contents
from ..settings import GEMINI_API_KEY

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
        sp = "\n".join(t.strip() for t in texts if t)
        if sp.strip():
            oai_messages.append({"role": "system", "content": sp.strip()})

    for msg in data.get("messages", []):
        role, content = msg.get("role", ""), msg.get("content", "")
        if role == "assistant" and isinstance(content, list):
            texts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        texts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        tc_block = block
                        tool_calls = [{
                            "id": tc_block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": tc_block.get("name", ""),
                                "arguments": json.dumps(tc_block.get("input", {}))}}]
                        oai_messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                        continue
                elif isinstance(block, str):
                    texts.append(block)
            if texts:
                oai_messages.append({"role": "assistant", "content": "\n".join(texts)})
        elif role == "user" and isinstance(content, list):
            texts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        texts.append({"type": "text", "text": block.get("text", "")})
                    elif block.get("type") == "image":
                        src = block.get("source", {})
                        if src.get("type") == "base64":
                            texts.append({"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"}})
                    elif block.get("type") == "tool_result":
                        tc_id = block.get("tool_use_id", "")
                        result = block.get("content", "")
                        if isinstance(result, list):
                            result = "\n".join(b.get("text", "") for b in result if isinstance(b, dict) and b.get("type") == "text")
                        oai_messages.append({"role": "tool", "content": str(result) if result else "", "tool_call_id": tc_id})
            if texts:
                oai_messages.append({"role": "user", "content": texts if texts else " ".join(texts)})
        elif role == "user" and isinstance(content, str) and not content.strip():
            continue
        else:
            oai_messages.append({"role": role, "content": content})

    tc = data.get("tool_choice", {})
    tool_choice = "auto"
    if isinstance(tc, dict) and tc.get("type") == "tool":
        tool_choice = {"type": "function", "function": {"name": tc.get("name", "")}}
    elif tc == "any":
        tool_choice = "required"
    elif isinstance(tc, str) and tc in ("auto", "any", "none"):
        tool_choice = "required" if tc == "any" else tc

    oai_body = {"model": data.get("model", "flash"), "messages": oai_messages, "stream": stream,
                "max_tokens": data.get("max_tokens", 8192), "user_id": data.get("user_id"),
                "use_memory": data.get("use_memory", False), "tool_choice": tool_choice}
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
    result = await cc.process()
    if not stream:
        return _nonstream(result, data)
    return _stream(result)


def _nonstream(resp, orig_data):
    oai = json.loads(resp.body)
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    content_text = msg.get("content") or ""
    tc = msg.get("tool_calls")
    usage = oai.get("usage", {})
    ant = {"id": oai.get("id", "msg_unknown"), "type": "message", "role": "assistant",
           "content": [{"type": "text", "text": content_text}],
           "model": orig_data.get("model", "unknown"),
           "stop_reason": ("end_turn" if choice.get("finish_reason") == "stop"
                          else "tool_use" if tc else "max_tokens"),
           "stop_sequence": None,
           "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
    if tc:
        for t in tc:
            fn = t.get("function", {})
            ant["content"].append({"type": "tool_use", "id": t.get("id", ""),
                                    "name": fn.get("name", ""),
                                    "input": json.loads(fn.get("arguments", "{}"))})
    return Response(json.dumps(ant, ensure_ascii=False), media_type="application/json",
                    headers={"x-request-id": resp.headers.get("x-request-id", "")})


def _stream(resp):
    msg_id = None
    has_tool = False

    async def gen():
        nonlocal msg_id, has_tool
        async for raw in resp.body_iterator:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta','delta': {'stop_reason': 'tool_use' if has_tool else 'end_turn','stop_sequence': None}})}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                return
            try:
                delta = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = delta.get("choices", [])
            if not choices:
                continue
            c = choices[0]
            d = c.get("delta", {})

            if not msg_id and delta.get("id"):
                msg_id = delta["id"]
                yield f"event: message_start\ndata: {json.dumps({'type': 'message_start','message': {'id': msg_id,'type': 'message','role': 'assistant','content': [],'model': delta.get('model','')}})}\n\n"

            tc = d.get("tool_calls")
            if tc:
                has_tool = True
                for t in tc:
                    fn = t.get("function", {})
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start','index': 0,'content_block': {'type': 'tool_use','id': t.get('id',''),'name': fn.get('name','')}})}\n\n"
                    args = fn.get("arguments", "")
                    if args:
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta','index': 0,'delta': {'type': 'input_json_delta','partial_json': args}})}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop','index': 0})}\n\n"

            content = d.get("content", "")
            if content:
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start','index': 0,'content_block': {'type': 'text','text': ''}})}\n\n"
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta','index': 0,'delta': {'type': 'text_delta','text': content}})}\n\n"
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop','index': 0})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


_GEMINI_COUNT_MODEL = "gemini-2.5-flash"


def _anthropic_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _anthropic_messages_for_gemini(data: dict) -> list:
    """将 Anthropic system/messages/tools 转为 Gemini count_tokens 输入。"""
    system_instruction = _anthropic_text(data.get("system", ""))
    messages = []
    if system_instruction:
        messages.append({"role": "user", "content": system_instruction})
    for message in data.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "user")
        content = message.get("content", "")
        parts = []
        tool_calls = []
        tool_results = []
        if isinstance(content, str):
            normalized_content = content
        else:
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    parts.append({"type": "text", "text": block.get("text", "")})
                elif block_type == "image":
                    source = block.get("source") or {}
                    if source.get("type") == "base64" and source.get("data"):
                        media_type = source.get("media_type") or "image/png"
                        parts.append({"type": "image_url", "image_url": {
                            "url": f"data:{media_type};base64,{source['data']}"
                        }})
                    elif source.get("type") == "url" and source.get("url"):
                        parts.append({"type": "image_url", "image_url": {"url": source["url"]}})
                elif block_type == "tool_use":
                    tool_calls.append({
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    })
                elif block_type == "tool_result":
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": _anthropic_text(block.get("content", "")),
                    })
            normalized_content = parts

        if role not in {"user", "assistant"}:
            role = "user"
        if normalized_content or tool_calls:
            converted = {"role": role, "content": normalized_content}
            if tool_calls:
                converted["tool_calls"] = tool_calls
            messages.append(converted)
        messages.extend(tool_results)

    tools = [tool for tool in data.get("tools") or [] if isinstance(tool, dict)]
    if tools:
        # Gemini Developer API 的 count_tokens 不支持 config.tools；将工具定义
        # 作为 JSON 内容交给 Gemini tokenizer 计数，避免漏掉工具 schema。
        messages.insert(0, {
            "role": "user",
            "content": json.dumps(tools, ensure_ascii=False, separators=(",", ":")),
        })
    return messages


async def anthropic_count_tokens(request):
    if request.method != "POST":
        return Response("仅支持 POST 请求", status_code=405, headers={"Allow": "POST"})
    try:
        data = json.loads(await request.body())
    except json.JSONDecodeError:
        return JSONResponse(
            {"type": "error", "error": {"message": "Invalid JSON"}}, status_code=400
        )
    try:
        messages = _anthropic_messages_for_gemini(data)
        client = genai.Client(api_key=GEMINI_API_KEY)
        result = await client.aio.models.count_tokens(
            model=_GEMINI_COUNT_MODEL,
            contents=build_gemini_contents(messages),
        )
        return JSONResponse({"input_tokens": result.total_tokens})
    except Exception as e:
        logger.warning("anthropic count_tokens via Gemini failed: %s", e, exc_info=True)
        return JSONResponse(
            {"type": "error", "error": {"message": "Gemini 词元计数失败"}},
            status_code=502,
        )
