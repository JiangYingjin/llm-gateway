import base64
import functools
import json
import logging
from typing import Any, Dict, List, Optional

from .settings import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias

logger = logging.getLogger(__name__)

_GEMINI_PARAMS_FORBIDDEN = frozenset({"$schema", "$defs", "additional_properties", "additionalProperties"})

_THOUGHT_SIG_CACHE: dict = {}
_THOUGHT_SIG_LOCK: Any = None
_MAX_THOUGHT_SIG_CACHE = 2000


_SIG_REDIS_PREFIX = "gemini:thought_sig:"
_SIG_REDIS_TTL = 3600


def _thought_sig_redis_key(session_key: str, tool_call_id: str) -> str:
    return f"{_SIG_REDIS_PREFIX}{session_key}:{tool_call_id}"


def _redis_setex(key: str, value: str, ttl: int) -> None:
    """签名缓存跨 worker 共享；Redis 不可用时静默降级到进程内。"""
    try:
        from .redis import rd
        rd.setex(key, ttl, value)
    except Exception:
        pass


def _redis_get(key: str) -> Optional[str]:
    try:
        from .redis import rd
        return rd.get(key)
    except Exception:
        return None


def store_thought_sig_for_gemini(session_key: str, tool_call_id: str, sig: bytes) -> None:
    global _THOUGHT_SIG_CACHE
    cache_key = f"{session_key}:{tool_call_id}"
    if len(_THOUGHT_SIG_CACHE) >= _MAX_THOUGHT_SIG_CACHE:
        _THOUGHT_SIG_CACHE = {}
    _THOUGHT_SIG_CACHE[cache_key] = sig
    raw = sig if isinstance(sig, bytes) else str(sig).encode("utf-8")
    _redis_setex(_thought_sig_redis_key(session_key, tool_call_id),
                 base64.b64encode(raw).decode("ascii"), _SIG_REDIS_TTL)


def get_thought_sig_for_gemini(session_key: str, tool_call_id: str) -> Optional[bytes]:
    cache_key = f"{session_key}:{tool_call_id}"
    cached = _THOUGHT_SIG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw = _redis_get(_thought_sig_redis_key(session_key, tool_call_id))
    if not raw:
        return None
    try:
        sig = base64.b64decode(raw)
    except (ValueError, TypeError):
        return None
    _THOUGHT_SIG_CACHE[cache_key] = sig
    return sig


def _strip_gemini_forbidden_params(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_gemini_forbidden_params(v) for k, v in obj.items()
                if not (k.startswith("$") or k in _GEMINI_PARAMS_FORBIDDEN)}
    if isinstance(obj, list):
        return [_strip_gemini_forbidden_params(x) for x in obj]
    return obj


def strip_gemini_forbidden_params(obj: Any) -> Any:
    """去掉 Gemini proto-JSON 不接受的 JSON Schema 关键字（$ 前缀 + 4 个特定键）。

    gemini（SDK）与 gemini-internal（手写 HTTP）共用同一套规则，避免同一 schema
    在两个协议下行为不一致。
    """
    return _strip_gemini_forbidden_params(obj)


@functools.lru_cache(maxsize=128)
def _strip_tools_cached(tools_json: str) -> str:
    tools = json.loads(tools_json)
    out = []
    for tool in tools:
        if tool.get("type") == "function":
            func = dict(tool.get("function", {}))
            if "parameters" in func and func["parameters"]:
                func["parameters"] = _strip_gemini_forbidden_params(func["parameters"])
            out.append({"type": "function", "function": func})
        else:
            out.append(dict(tool))
    return json.dumps(out, ensure_ascii=False)


def strip_openai_tools_for_gemini_compat(tools: list) -> list:
    if not tools:
        return []
    return json.loads(_strip_tools_cached(json.dumps(tools, sort_keys=True)))


def find_function_name_by_tool_call_id(messages: list, tool_call_id: str) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            for tc in (msg.get("tool_calls") or []):
                if isinstance(tc, dict) and tc.get("id") == tool_call_id:
                    return (tc.get("function") or {}).get("name", "")
    return ""


def messages_include_image(messages: list) -> bool:
    """请求消息中是否携带图像输入。

    覆盖 Chat Completions 的 image_url 与 Responses 的 input_image 内容块，
    以及 function_call_output / custom_tool_call_output 的 output 中携带的图片
    （后者是工具返回截图的常见路径）。
    """
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        for field in ("content", "output"):
            parts = m.get(field)
            if not isinstance(parts, list):
                continue
            for item in parts:
                if not isinstance(item, dict):
                    continue
                if item.get("type") not in ("image_url", "input_image"):
                    continue
                iv = item.get("image_url")
                # image_url 可能是字符串（Responses）或 {"url": ...} 字典（Chat Completions）；
                # 空 url 视为无图，避免把占位块误判成图像输入。
                if isinstance(iv, dict):
                    if iv.get("url"):
                        return True
                elif iv:
                    return True
                if item.get("file_id"):
                    return True
    return False


def _parse_image_url(url: str):
    from google.genai import types
    from google.genai.types import Part, Blob
    if url.startswith("data:"):
        try:
            meta, b64 = url.split(",", 1)
            mime = meta[len("data:"):].split(";", 1)[0]
            if mime and b64:
                return Part(inline_data=Blob(mime_type=mime, data=b64))
        except ValueError:
            logger.error("Error parsing data URI: %s", url)
            return None
    else:
        url_lower = url.lower()
        if ".jpg" in url_lower or ".jpeg" in url_lower:
            mime = "image/jpeg"
        elif ".png" in url_lower:
            mime = "image/png"
        elif ".gif" in url_lower:
            mime = "image/gif"
        elif ".webp" in url_lower:
            mime = "image/webp"
        else:
            mime = "image/png"
        try:
            return Part(file_data=Blob(uri=url, mime_type=mime))
        except Exception as e:
            logger.error("Error parsing image URL: %s: %s", url, e)
            return None


def convert_openai_tools_to_gemini(tools: list):
    from google.genai import types
    if not tools:
        return []
    fds = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            name = func.get("name", "")
            desc = func.get("description", "")
            params = _strip_gemini_forbidden_params(func.get("parameters", {}))
            if name:
                fds.append(types.FunctionDeclaration(name=name, description=desc, parameters=params))
    return [types.Tool(function_declarations=fds)] if fds else []


def build_gemini_contents(messages: list, session_key: str | None = None):
    from google.genai import types
    from google.genai.types import Content, Part
    contents = []
    for msg in messages:
        role = msg.get("role", "user")
        gemini_role = {"user": "user", "assistant": "model", "system": "user", "tool": "function"}.get(role, "user")
        content = msg.get("content", "")
        parts = []

        if role == "tool":
            tc_id = msg.get("tool_call_id", "")
            if tc_id and content is not None:
                fn = msg.get("name", "") or find_function_name_by_tool_call_id(messages, tc_id) or "function"
                try:
                    rd = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    rd = {"result": content}
                try:
                    parts.append(Part(function_response=types.FunctionResponse(name=fn, response=rd)))
                except Exception as e:
                    logger.error("Error creating functionResponse: %s", e)
                    parts.append(Part(text=str(content)))
            else:
                parts.append(Part(text=str(content) if content else ""))

        elif role == "assistant":
            if isinstance(content, str) and content:
                parts.append(Part(text=content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            t = item.get("text", "")
                            if t:
                                parts.append(Part(text=t))
                        elif item.get("type") == "image_url":
                            url = (item.get("image_url") or {}).get("url", "")
                            if url:
                                ip = _parse_image_url(url)
                                if ip:
                                    parts.append(ip)

            for tc in (msg.get("tool_calls") or []):
                if isinstance(tc, dict):
                    fn = (tc.get("function") or {}).get("name", "")
                    args_str = (tc.get("function") or {}).get("arguments", "{}")
                    ts = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature") or tc.get("thought_signature")
                    if ts and isinstance(ts, str):
                        if ts.startswith("base64:"):
                            try:
                                ts = base64.b64decode(ts[7:])
                            except Exception:
                                ts = ts.encode("utf-8")
                        else:
                            ts = ts.encode("utf-8")
                    if not ts and session_key:
                        cached = get_thought_sig_for_gemini(session_key, tc.get("id", ""))
                        if cached is not None:
                            ts = cached
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str
                        pk = {"function_call": types.FunctionCall(name=fn, args=args)}
                        if ts is not None:
                            pk["thought_signature"] = ts
                        parts.append(Part(**pk))
                    except (json.JSONDecodeError, Exception) as e:
                        logger.error("Error parsing tool_call arguments: %s", e)
                        continue

        else:
            if isinstance(content, str):
                if content:
                    parts.append(Part(text=content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            t = item.get("text", "")
                            if t:
                                parts.append(Part(text=t))
                        elif item.get("type") == "image_url":
                            url = (item.get("image_url") or {}).get("url", "")
                            if url:
                                ip = _parse_image_url(url)
                                if ip:
                                    parts.append(ip)

        if parts:
            contents.append(Content(role=gemini_role, parts=parts))
    return contents


def _gemini_image_part_dict(url: str) -> Optional[dict]:
    """image_url → proto-JSON part（data URL 走 inlineData，远程走 fileData）。"""
    if url.startswith("data:"):
        try:
            meta, b64 = url.split(",", 1)
            mime = meta[len("data:"):].split(";", 1)[0]
            if mime and b64:
                return {"inlineData": {"mimeType": mime, "data": b64}}
        except ValueError:
            logger.error("Error parsing data URI: %s", url)
        return None
    url_lower = url.lower()
    if ".jpg" in url_lower or ".jpeg" in url_lower:
        mime = "image/jpeg"
    elif ".png" in url_lower:
        mime = "image/png"
    elif ".gif" in url_lower:
        mime = "image/gif"
    elif ".webp" in url_lower:
        mime = "image/webp"
    else:
        mime = "image/png"
    return {"fileData": {"fileUri": url, "mimeType": mime}}


def build_gemini_contents_dict(messages: list, session_key: Optional[str] = None) -> list[dict]:
    """build_gemini_contents 的 proto-JSON dict 版（供手写 HTTP 传输使用，语义保持一致）。"""
    contents = []
    for msg in messages:
        role = msg.get("role", "user")
        gemini_role = {"user": "user", "assistant": "model", "system": "user", "tool": "function"}.get(role, "user")
        content = msg.get("content", "")
        parts = []

        if role == "tool":
            tc_id = msg.get("tool_call_id", "")
            if tc_id and content is not None:
                fn = msg.get("name", "") or find_function_name_by_tool_call_id(messages, tc_id) or "function"
                try:
                    rd = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    rd = {"result": content}
                parts.append({"functionResponse": {"name": fn, "response": rd}})
            else:
                parts.append({"text": str(content) if content else ""})

        elif role == "assistant":
            if isinstance(content, str) and content:
                parts.append({"text": content})
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            t = item.get("text", "")
                            if t:
                                parts.append({"text": t})
                        elif item.get("type") == "image_url":
                            url = (item.get("image_url") or {}).get("url", "")
                            if url:
                                ip = _gemini_image_part_dict(url)
                                if ip:
                                    parts.append(ip)

            for tc in (msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = (tc.get("function") or {}).get("name", "")
                args_str = (tc.get("function") or {}).get("arguments", "{}")
                ts = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature") or tc.get("thought_signature")
                if ts and isinstance(ts, str):
                    if ts.startswith("base64:"):
                        try:
                            ts = base64.b64decode(ts[7:])
                        except Exception:
                            ts = ts.encode("utf-8")
                    else:
                        ts = ts.encode("utf-8")
                if not ts and session_key:
                    cached = get_thought_sig_for_gemini(session_key, tc.get("id", ""))
                    if cached is not None:
                        ts = cached
                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    logger.error("Error parsing tool_call arguments: %s", args_str)
                    continue
                part = {"functionCall": {"name": fn, "args": args}}
                if ts is not None:
                    part["thoughtSignature"] = (
                        base64.b64encode(ts).decode() if isinstance(ts, bytes) else ts
                    )
                parts.append(part)

        else:
            if isinstance(content, str):
                if content:
                    parts.append({"text": content})
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            t = item.get("text", "")
                            if t:
                                parts.append({"text": t})
                        elif item.get("type") == "image_url":
                            url = (item.get("image_url") or {}).get("url", "")
                            if url:
                                ip = _gemini_image_part_dict(url)
                                if ip:
                                    parts.append(ip)

        if parts:
            contents.append({"role": gemini_role, "parts": parts})
    return contents


def convert_openai_tools_to_gemini_dict(tools: list) -> list[dict]:
    """convert_openai_tools_to_gemini 的 proto-JSON dict 版。"""
    if not tools:
        return []
    fds = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            name = func.get("name", "")
            if not name:
                continue
            decl = {"name": name}
            if func.get("description"):
                decl["description"] = func["description"]
            params = _strip_gemini_forbidden_params(func.get("parameters") or {})
            if params:
                decl["parameters"] = params
            fds.append(decl)
    return [{"functionDeclarations": fds}] if fds else []


def _normalize_tool_arguments(args) -> str:
    """把 tool_call 的 arguments 归一化为合法 JSON **对象**字符串。

    OpenAI 规范里 function.arguments 是「序列化后的 JSON 对象」。历史中若混入
    非对象 JSON（如整数 ``2``、数组/裸串）或非法碎片（如流式碎裂残留的 ``head``），
    部分上游（方舟）会 ``json.loads`` 后对 int 调 ``.items()`` →
    ``'int' object has no attribute 'items'``，或报 missing input.arguments。
    这里统一兜底为 ``{}``，避免上游解析崩溃（2026-09-14 修复）。
    """
    if isinstance(args, dict):
        return json.dumps(args, ensure_ascii=False)
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return "{}"
        try:
            parsed = json.loads(s)
        except (ValueError, TypeError):
            return "{}"
        if isinstance(parsed, dict):
            return s
        return "{}"
    return "{}"


def _tool_call_to_openai(tc):
    func = tc.get("function", {})
    return {
        "id": tc.get("id", ""),
        "type": tc.get("type", "function"),
        "function": {
            "name": func.get("name", ""),
            "arguments": _normalize_tool_arguments(func.get("arguments", "{}")),
        },
    }


_INTERRUPTED_TOOL_RESULT = "Error: tool call was interrupted before returning a result."


def sanitize_tool_messages(messages: list) -> list:
    """归一化不完整的 tool_calls / tool 消息序列，避免上游 400 与连环 failover。

    背景：agent 在工具执行途中被打断（用户取消 / 进程退出 / 断连），或客户端收到
    被错误拆分的流式 tool_calls（见 ``adapters/responses.py::_stream`` 修复）时，
    历史会留下非法序列。OpenAI 兼容上游（方舟 / DeepSeek / OpenRouter / opencode）
    要求「assistant 带 tool_calls 后，必须有**紧跟**的 tool 结果覆盖每个 tool_call_id」，
    否则 400：

    - chat-completions：``An assistant message with 'tool_calls' must be followed by
      tool messages responding to each 'tool_call_id'. (insufficient tool messages...)``
    - responses：``No tool output found for tool call call_xxx``

    注意「紧跟」是硬要求：即使 tool 结果在历史后段存在，只要中间隔了别的消息
    （如另一个 assistant），上游同样报错。此类请求非法，换任何叶子都一样失败，却会
    触发对所有候选连环 failover 并误标冷却（2026-09-14 dsv4f 连环故障即此）。

    处理（幂等、不改动入参）：
    - 把每个 tool 结果**就近重排**到声明它的 assistant 之后（满足紧跟要求）；
    - 为「有 tool_call、无结果」的调用补一条中断占位 tool 消息；
    - 将「无对应 tool_call」的孤立 / 重复 tool 结果降级为 user 文本，规避另一类 400。
    """
    if not messages:
        return messages
    declared_ids = set()
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    declared_ids.add(tc["id"])
    tool_by_id: dict = {}
    for msg in messages:
        if msg.get("role") == "tool":
            cid = msg.get("tool_call_id")
            if cid and cid not in tool_by_id:
                tool_by_id[cid] = msg

    out = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            cid = msg.get("tool_call_id", "")
            first = tool_by_id.get(cid)
            if cid in declared_ids and first is msg:
                # 已就近插入到所属 assistant 之后，跳过原位置
                continue
            # 无 cid / 孤立 / 重复 / 未被任何 assistant 声明的结果 → 降级为 user 文本
            text = _content_to_str(msg.get("content", ""))
            out.append({"role": "user", "content": f"工具返回结果：\n{text}"})
            continue
        out.append(msg)
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                cid = tc.get("id", "")
                if not cid:
                    continue
                real = tool_by_id.get(cid)
                if real is not None:
                    out.append(real)
                else:
                    synthetic = {"role": "tool", "tool_call_id": cid,
                                 "content": _INTERRUPTED_TOOL_RESULT}
                    name = (tc.get("function") or {}).get("name", "")
                    if name:
                        synthetic["name"] = name
                    out.append(synthetic)
    return out


def build_openai_compatible_messages(messages: list, *, thinking: bool = False):
    oai = []
    for msg in messages:
        role = msg.get("role", "user")
        # OpenAI 专属 developer role（Codex 客户端常用）：方舟等上游的
        # chat-completions 兼容接口不识别（400 unknown variant），统一归一化为 system
        if role == "developer":
            role = "system"
        content = msg.get("content", "")
        om = {"role": role}
        if isinstance(content, str):
            om["content"] = content
        elif isinstance(content, list):
            om["content"] = content
        else:
            om["content"] = str(content) if content is not None else ""
        if role == "assistant":
            tcs = msg.get("tool_calls", [])
            if tcs:
                om["tool_calls"] = [_tool_call_to_openai(tc) for tc in tcs if isinstance(tc, dict)]
            # DeepSeek chat-completions thinking 模式：带 tool_calls 的 assistant 必须回传
            # reasoning_content，否则 400 "The `reasoning_content` in the thinking mode must be
            # passed back to the API."（工具调用循环里上游某轮无思考文本时客户端无从回传）。
            # 有则透传，无则注入占位（空格即可通过，实测空串仍 400）。
            rc = msg.get("reasoning_content")
            if not isinstance(rc, str) or not rc.strip():
                alt = msg.get("reasoning")
                rc = alt if isinstance(alt, str) and alt.strip() else None
            if rc:
                om["reasoning_content"] = rc
            elif thinking and tcs:
                om["reasoning_content"] = " "
        if role == "tool":
            tc_id = msg.get("tool_call_id", "")
            name = msg.get("name", "")
            if not name and tc_id:
                name = find_function_name_by_tool_call_id(messages, tc_id) or "function"
            if tc_id:
                om["tool_call_id"] = tc_id
            if name:
                om["name"] = name
        oai.append(om)
    return oai


def filter_openai_compatible_tools(tools: list) -> list:
    """仅保留 function 类型工具；web_search 等内置工具（无 function 字段）多数
    上游（方舟/DeepSeek/opencode）不识别，透传会导致 400 或空转，统一过滤。"""
    if not tools:
        return []
    out = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "function":
            out.append(t)
    return out


def _content_to_str(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("text"):
                    texts.append(str(item["text"]))
                elif item.get("output"):
                    texts.append(str(item["output"]))
            else:
                texts.append(str(item))
        return "\n".join(t for t in texts if t)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content) if content else ""


def build_responses_input(messages: list, *, thinking: bool = False) -> list:
    """OpenAI Responses API 标准 items 数组格式输入。

    - user/system/developer/assistant 消息（文本/图像）→ message item
    - assistant 历史 tool_calls → function_call item
    - tool 结果消息 → function_call_output item（须与 function_call 配对）
    - 孤立的 tool 结果（call_id 无配对 function_call）→ 降级为文本消息，
      避免上游 OpenAI Responses 在 HTTP 模式下报
      "function_call_output requires item_reference ids matching each call_id"。
    - assistant 的 reasoning_content（DeepSeek thinking 模式）→ reasoning item：
      DeepSeek Responses API 在 thinking 模式下，工具调用循环（input 以
      function_call_output 结尾、无后续 user 分隔）要求 assistant 的思考文本必须回传，
      否则 400 "The reasoning_text in the thinking mode must be passed back to the API."
    - thinking 模式下带 tool_calls 但缺失 reasoning_content 的 assistant（上游某轮
      未输出思考文本，客户端无从回传）：注入占位 reasoning item（text=" "），
      规避 DeepSeek 的必回传校验（实测空字符串仍 400，空格/非空文本通过）。
    """
    known_call_ids = set()
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    known_call_ids.add(tc["id"])

    items = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "tool":
            cid = msg.get("tool_call_id", "")
            out = _content_to_str(content)
            if cid and cid in known_call_ids:
                items.append({"type": "function_call_output", "call_id": cid, "output": out})
            else:
                name = msg.get("name", "") or cid or "工具"
                items.append({"type": "message", "role": "user",
                              "content": [{"type": "input_text",
                                           "text": f"工具「{name}」的返回结果：\n{out}"}]})
            continue
        parts = []
        if role == "assistant":
            # DeepSeek Responses thinking 模式：思考文本须以 reasoning item 回传
            # （content 必须是 reasoning_text part 数组，字符串格式会反序列化失败），
            # 放在该 assistant 的 message/function_call items 之前以便上游合并。
            rc = msg.get("reasoning_content")
            if not isinstance(rc, str):
                rc = msg.get("reasoning") if isinstance(msg.get("reasoning"), str) else None
            if rc and rc.strip():
                items.append({"type": "reasoning",
                              "content": [{"type": "reasoning_text", "text": rc}]})
            elif thinking and msg.get("tool_calls"):
                # 工具调用循环中上游某轮未输出思考文本 → 客户端无 reasoning_content 可回传；
                # 缺失时 DeepSeek 会 400，注入占位 reasoning（空格文本即可通过校验）。
                items.append({"type": "reasoning",
                              "content": [{"type": "reasoning_text", "text": " "}]})
            if isinstance(content, str):
                if content.strip():
                    parts.append({"type": "output_text", "text": content})
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    typ = item.get("type")
                    if typ in ("text", "input_text", "output_text") and item.get("text"):
                        parts.append({"type": "output_text", "text": item["text"]})
                    elif typ == "refusal" and item.get("refusal"):
                        parts.append({"type": "refusal", "refusal": item["refusal"]})
            elif content:
                parts.append({"type": "output_text", "text": _content_to_str(content)})
        elif isinstance(content, str):
            if content.strip():
                parts.append({"type": "input_text", "text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                typ = item.get("type")
                if typ in ("text", "input_text") and item.get("text"):
                    parts.append({"type": "input_text", "text": item["text"]})
                elif typ in ("image_url", "input_image"):
                    url = item.get("image_url")
                    img_url = url.get("url", url) if isinstance(url, dict) else url
                    if img_url:
                        parts.append({"type": "input_image", "image_url": img_url})
                elif typ == "input_file":
                    parts.append(dict(item))
        else:
            if content:
                parts.append({"type": "input_text", "text": _content_to_str(content)})
        if parts:
            items.append({"type": "message", "role": role, "content": parts})
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                items.append({"type": "function_call",
                              "call_id": tc.get("id", ""),
                              "name": fn.get("name", ""),
                              "arguments": _normalize_tool_arguments(fn.get("arguments", "{}"))})
    return items


def _has_reasoning_text(part: dict) -> bool:
    """该 part 是否带可回传的 reasoning_text。

    判定标准是「非空字符串」而非「非空白」：DeepSeek 实测接受单个空格 `" "`、
    只拒绝空串 `""`（2026-11-10）。若这里用 `.strip()`，空格占位会被当成缺失，
    导致同一份 input 反复被判为需要修补（日志噪声 + 幂等性破坏）。
    """
    return str(part.get("text") or "") != ""


def _reasoning_has_text(item: dict) -> bool:
    """该 reasoning item 是否已带可回传的 reasoning_text。"""
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            if (isinstance(part, dict) and part.get("type") == "reasoning_text"
                    and _has_reasoning_text(part)):
                return True
    return False


def _normalize_reasoning(item: dict) -> dict:
    """补齐 reasoning item 的 content：优先用原 reasoning_text，其次 summary，最后占位。"""
    if _reasoning_has_text(item):
        return item
    texts = []
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "reasoning_text":
                text = str(part.get("text") or "")
                if text != "":
                    texts.append(text)
    if not texts:
        summary = item.get("summary")
        if isinstance(summary, list):
            for part in summary:
                if isinstance(part, dict) and str(part.get("text") or "").strip():
                    texts.append(str(part["text"]))
    fixed = dict(item)
    fixed["content"] = [{"type": "reasoning_text", "text": "\n".join(texts) if texts else " "}]
    return fixed


def _starts_assistant_turn(item: dict) -> bool:
    """是否属于「assistant 输出轮次」的组成 item（可在其中出现/插入 reasoning）。"""
    if not isinstance(item, dict):
        return False
    if item.get("type") in ("reasoning", "function_call"):
        return True
    return item.get("role") == "assistant"


def _reasoning_echo_plan(items: list) -> "tuple[dict[int, None], dict[int, dict]]":
    """扫描 input，返回（需插入占位的轮次起点集合，需修补的 reasoning 下标 → 新 item）。

    每条 function_call 回溯到它所属轮次的起点；同一轮多个并行 function_call
    只用轮次起点去重，保证一轮只补一次。
    """
    insert_at: dict[int, None] = {}
    fix_at: dict[int, dict] = {}
    for i, item in enumerate(items):
        if not (isinstance(item, dict) and item.get("type") == "function_call"):
            continue
        start = i
        while start > 0 and _starts_assistant_turn(items[start - 1]):
            start -= 1
        reasoning_idx = next((j for j in range(start, i + 1)
                              if isinstance(items[j], dict)
                              and items[j].get("type") == "reasoning"), None)
        if reasoning_idx is None:
            insert_at.setdefault(start, None)
        elif not _reasoning_has_text(items[reasoning_idx]):
            # 已有 reasoning 但正文为空 → 用原文本/summary/占位补足（空串同样 400）
            fix_at.setdefault(reasoning_idx, _normalize_reasoning(items[reasoning_idx]))
    return insert_at, fix_at


def responses_reasoning_echo(items: list, *, thinking: bool) -> list:
    """原生 Responses 透传前的 reasoning 回传兜底。

    背景（2026-11-10 实测）：DeepSeek（`api.deepseek.com` 原生 Responses）在 thinking 模式下
    要求**每个带 `function_call` 的 assistant 轮次**都必须回传该轮 reasoning，缺失即 400
    `The reasoning_text in the thinking mode must be passed back to the API.`。

    与 `build_responses_input` 的区别：那个函数只作用于「Chat 消息 → Responses items」的转换
    路径（客户端发 chat 结构、或落到 chat 叶子）；原生 Responses 叶子拿到的 `input` 是客户端
    已构造好的 Responses items 数组，`build_responses_input` 完全不参与。于是同一个非法请求
    打兼容层叶子返回 200、打原生叶子返回 400。

    本函数补上这条路径，规则全部来自实测：
    - **逐轮补**：3 轮工具循环里只补首轮或只补末轮都仍 400（不是「补一处就够」）；
    - **文本必须非空**：`text=""` 仍 400，`text=" "` 通过；
    - **必须是 `content[].reasoning_text`**：只给 `summary` 仍 400。

    `thinking=False`（如 `effort=none`）时原样返回——关闭思考的上游不做回传校验。
    """
    if not thinking or not isinstance(items, list) or not items:
        return items

    insert_at, fix_at = _reasoning_echo_plan(items)
    if not insert_at and not fix_at:
        return items

    out: list = []
    for i, item in enumerate(items):
        if i in insert_at:
            # 该轮完全没有 reasoning：在轮次最前面注入占位（实测空格即可通过校验）
            out.append({"type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": " "}]})
        out.append(fix_at.get(i, item))
    return out


def reasoning_echo_gaps(items: list) -> int:
    """返回需要 reasoning 回传兜底的轮次数（0 表示无需修补）。

    供调用方判断是否发生了「静默修补」并留痕，避免上游真实 reasoning 缺失被掩盖。
    """
    if not isinstance(items, list) or not items:
        return 0
    insert_at, fix_at = _reasoning_echo_plan(items)
    return len(insert_at) + len(fix_at)


def extract_prompt_from_messages(messages: list) -> str:
    if not messages:
        return ""
    last = messages[-1].get("content")
    if isinstance(last, str):
        return last
    if isinstance(last, list):
        texts = [i.get("text", "") for i in last if isinstance(i, dict) and i.get("type") == "text"]
        return "".join(texts)
    return ""
