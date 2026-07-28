"""消息格式转换工具函数"""

import base64
import functools
import json
import logging
import threading
from typing import List, Dict, Any, Optional

# 服务端缓存：客户端可能不回传 extra_content，用 (session_key, tool_call_id) 存 thought_signature 字节，下一轮注入
_THOUGHT_SIG_CACHE: Dict[tuple, bytes] = {}
_THOUGHT_SIG_LOCK = threading.Lock()
_MAX_THOUGHT_SIG_CACHE = 2000


def store_thought_sig_for_gemini(
    session_key: Optional[str], tool_call_id: str, value: bytes
) -> None:
    if not session_key:
        return
    with _THOUGHT_SIG_LOCK:
        if len(_THOUGHT_SIG_CACHE) >= _MAX_THOUGHT_SIG_CACHE:
            _THOUGHT_SIG_CACHE.pop(next(iter(_THOUGHT_SIG_CACHE)), None)
        _THOUGHT_SIG_CACHE[(session_key, tool_call_id)] = value


def get_thought_sig_for_gemini(
    session_key: Optional[str], tool_call_id: str
) -> Optional[bytes]:
    if not session_key:
        return None
    with _THOUGHT_SIG_LOCK:
        return _THOUGHT_SIG_CACHE.get((session_key, tool_call_id))


from google.genai.types import Content, Part, Blob
from google.genai import types

# Gemini 的 parameters schema 中不允许的键（OpenAI/JSON Schema 常见）
_GEMINI_PARAMS_FORBIDDEN = frozenset({"$schema", "$defs", "additional_properties", "additionalProperties"})


def _strip_gemini_forbidden_params(obj: Any) -> Any:
    """递归移除 Gemini 不接受的 schema 键（如 $schema、additional_properties）。"""
    if isinstance(obj, dict):
        return {
            k: _strip_gemini_forbidden_params(v)
            for k, v in obj.items()
            if not (k.startswith("$") or k in _GEMINI_PARAMS_FORBIDDEN)
        }
    if isinstance(obj, list):
        return [_strip_gemini_forbidden_params(x) for x in obj]
    return obj


def convert_openai_tools_to_gemini(tools: List[Dict]) -> List[types.Tool]:
    """将 OpenAI 格式的 tools 转换为 Gemini 格式

    Args:
        tools: OpenAI 格式的 tools 列表

    Returns:
        List[types.Tool]: Gemini 格式的 tools 列表
    """
    if not tools:
        return []

    function_declarations = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            func_name = func.get("name", "")
            func_description = func.get("description", "")
            raw_params = func.get("parameters", {})
            func_parameters = _strip_gemini_forbidden_params(raw_params)

            if func_name:
                function_declarations.append(
                    types.FunctionDeclaration(
                        name=func_name,
                        description=func_description,
                        parameters=func_parameters,
                    )
                )

    if function_declarations:
        return [types.Tool(function_declarations=function_declarations)]
    return []


@functools.lru_cache(maxsize=128)
def _strip_tools_cached(tools_json: str) -> str:
    """工具 schema 缓存工作函数（输入/出均为 JSON 字符串，支持 lru_cache）。"""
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


def strip_openai_tools_for_gemini_compat(tools: List[Dict]) -> List[Dict]:
    """返回 OpenAI 格式的 tools，但 parameters 已去掉 Gemini 不接受的键。

    用于经 OpenRouter 转 Google 时避免 400（Unknown name \"additional_properties\" 等）。
    不改变其它字段，仅递归清理 parameters 内的 $schema、additional_properties 等。
    """
    if not tools:
        return []
    return json.loads(_strip_tools_cached(json.dumps(tools, sort_keys=True)))


def find_function_name_by_tool_call_id(messages: List[Dict], tool_call_id: str) -> str:
    """从之前的消息中查找 tool_call_id 对应的函数名

    Args:
        messages: 消息列表
        tool_call_id: tool_call 的 ID

    Returns:
        str: 函数名，如果找不到则返回空字符串
    """
    # 从后往前查找，找到包含该 tool_call_id 的 assistant 消息
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            tool_calls = msg.get("tool_calls", [])
            for tool_call in tool_calls:
                if tool_call.get("id") == tool_call_id:
                    func_info = tool_call.get("function", {})
                    return func_info.get("name", "")
    return ""


def _parse_image_url(url: str) -> Part:
    """解析图片 URL 并创建对应的 Part

    Args:
        url: 图片 URL（支持 data URI 或普通 URL）

    Returns:
        Part: Gemini 格式的图片 Part
    """
    if url.startswith("data:"):
        try:
            metadata_part, b64_data = url.split(",", 1)
            if metadata_part.startswith("data:"):
                mime_type_section = metadata_part[len("data:") :]
                actual_mime_type = mime_type_section.split(";", 1)[0]
                if actual_mime_type and b64_data:
                    return Part(
                        inline_data=Blob(
                            mime_type=actual_mime_type,
                            data=b64_data,
                        )
                    )
        except ValueError:
            logging.error(f"Error parsing data URI: {url}")
            return None
    else:
        # 根据文件扩展名猜测 MIME 类型
        guessed_mime_type = "image/png"  # Default
        url_lower = url.lower()
        if ".jpg" in url_lower or ".jpeg" in url_lower:
            guessed_mime_type = "image/jpeg"
        elif ".png" in url_lower:
            guessed_mime_type = "image/png"
        elif ".gif" in url_lower:
            guessed_mime_type = "image/gif"
        elif ".webp" in url_lower:
            guessed_mime_type = "image/webp"

        try:
            return Part(
                file_data=Blob(
                    uri=url,
                    mime_type=guessed_mime_type,
                )
            )
        except Exception as e:
            logging.error(f"Error parsing image URL: {url}: {e}")
            return None


def build_gemini_contents(
    messages: List[Dict],
    session_key: Optional[str] = None,
) -> List[Content]:
    """将 OpenAI 标准 messages 转为 Gemini SDK Content 列表，支持文本、图片和 tools。

    若 assistant 的 tool_calls 未带 thought_signature（客户端未回传），则从服务端缓存按 (session_key, tool_call_id) 注入。
    """
    contents = []
    for msg in messages:
        openai_role = msg.get("role", "user")
        gemini_role = {
            "user": "user",
            "assistant": "model",
            "system": "user",
            "tool": "function",
        }.get(openai_role, "user")

        content = msg.get("content", "")
        parts = []

        # 处理 tool 角色的消息（functionResponse）
        if openai_role == "tool":
            tool_call_id = msg.get("tool_call_id", "")
            if tool_call_id and content is not None:
                # 优先使用消息中的 name，否则从之前的消息中查找
                function_name = msg.get("name", "")
                if not function_name:
                    function_name = find_function_name_by_tool_call_id(
                        messages, tool_call_id
                    )
                # 如果还是找不到，使用默认值
                if not function_name:
                    function_name = "function"

                # 创建 functionResponse
                try:
                    # 尝试解析 content 为 JSON，如果不是则作为字符串
                    if isinstance(content, str):
                        try:
                            response_data = json.loads(content)
                        except json.JSONDecodeError:
                            response_data = {"result": content}
                    else:
                        response_data = (
                            content
                            if isinstance(content, dict)
                            else {"result": str(content)}
                        )

                    parts.append(
                        Part(
                            function_response=types.FunctionResponse(
                                name=function_name,
                                response=response_data,
                            )
                        )
                    )
                except Exception as e:
                    logging.error(f"Error creating functionResponse: {e}")
                    # 降级处理：作为文本内容
                    parts.append(Part(text=str(content)))
            else:
                # 如果没有 tool_call_id，作为普通文本处理
                parts.append(Part(text=str(content) if content else ""))

        # 处理 assistant 角色的消息（可能包含 tool_calls）
        elif openai_role == "assistant":
            # 处理文本内容
            if isinstance(content, str) and content:
                parts.append(Part(text=content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        item_type = item.get("type", "")
                        if item_type == "text":
                            text = item.get("text", "")
                            if text:
                                parts.append(Part(text=text))
                        elif item_type == "image_url":
                            image_url_obj = item.get("image_url", {})
                            url = image_url_obj.get("url", "")
                            if url:
                                image_part = _parse_image_url(url)
                                if image_part:
                                    parts.append(image_part)

            # 处理 tool_calls（转换为 functionCall），回传 thought_signature（Gemini 3 必须）
            tool_calls = msg.get("tool_calls", [])
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    function_info = tool_call.get("function", {})
                    function_name = function_info.get("name", "")
                    arguments_str = function_info.get("arguments", "{}")
                    thought_sig = (tool_call.get("extra_content") or {}).get(
                        "google", {}
                    ).get("thought_signature") or tool_call.get("thought_signature")
                    if thought_sig and isinstance(thought_sig, str):
                        # 我方 Gemini 提供者用 base64 发客户端，客户端原样回传，此处解码后回传 Gemini
                        if thought_sig.startswith("base64:"):
                            try:
                                thought_sig = base64.b64decode(thought_sig[7:])
                            except Exception:
                                thought_sig = thought_sig.encode("utf-8")
                        else:
                            thought_sig = thought_sig.encode("utf-8")
                    if not thought_sig and session_key:
                        # 客户端未回传时从服务端缓存注入（OpenHands 等可能不带 extra_content）
                        cached = get_thought_sig_for_gemini(
                            session_key, tool_call.get("id", "")
                        )
                        if cached is not None:
                            thought_sig = cached
                    if not thought_sig:
                        thought_sig = None

                    try:
                        # 解析 arguments（可能是 JSON 字符串）
                        if isinstance(arguments_str, str):
                            arguments = json.loads(arguments_str)
                        else:
                            arguments = arguments_str

                        part_kw = {
                            "function_call": types.FunctionCall(
                                name=function_name,
                                args=arguments,
                            )
                        }
                        if thought_sig is not None:
                            part_kw["thought_signature"] = thought_sig
                        parts.append(Part(**part_kw))
                    except (json.JSONDecodeError, Exception) as e:
                        logging.error(f"Error parsing tool_call arguments: {e}")
                        # 如果解析失败，跳过这个 tool_call
                        continue

        # 处理 user 和 system 角色的消息
        else:
            if isinstance(content, str):
                parts.append(Part(text=content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        item_type = item.get("type", "")
                        if item_type == "text":
                            text = item.get("text", "")
                            if text:
                                parts.append(Part(text=text))
                        elif item_type == "image_url":
                            image_url_obj = item.get("image_url", {})
                            url = image_url_obj.get("url", "")
                            if url:
                                image_part = _parse_image_url(url)
                                if image_part:
                                    parts.append(image_part)

        if parts:
            contents.append(Content(role=gemini_role, parts=parts))
    return contents


def _tool_call_to_openai(tool_call: Dict) -> Dict:
    """单条 tool_call 转为 OpenAI/OpenRouter 所需格式（仅 id/type/function，去掉 extra_content 等）。"""
    func = tool_call.get("function", {})
    return {
        "id": tool_call.get("id", ""),
        "type": tool_call.get("type", "function"),
        "function": {
            "name": func.get("name", ""),
            "arguments": (
                func.get("arguments", "{}")
                if isinstance(func.get("arguments"), str)
                else json.dumps(func.get("arguments", {}))
            ),
        },
    }


def build_openai_compatible_messages(messages: List[Dict]) -> List[Dict]:
    """将内部消息列表转换为 OpenAI/OpenRouter 兼容的格式，特别是处理图像与 tool 消息。

    OpenRouter/OpenAI 要求：每条 role=tool 的 tool_call_id 必须能在前一条 assistant 的 tool_calls 中找到对应 id，
    故 assistant 消息必须带上 tool_calls 数组。role=tool 时需至少包含 name 或 tool_call_id。
    """
    openai_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        openai_msg = {"role": role}
        if isinstance(content, str):
            openai_msg["content"] = content
        elif isinstance(content, list):
            # OpenAI SDK v1.x supports list content directly for multimodal
            openai_msg["content"] = content
        else:
            openai_msg["content"] = str(content) if content is not None else ""
        # assistant 消息若有 tool_calls 必须原样带上，否则下游会报 "No tool call found for function call output"
        if role == "assistant":
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                openai_msg["tool_calls"] = [
                    _tool_call_to_openai(tc)
                    for tc in tool_calls
                    if isinstance(tc, dict)
                ]
            # DeepSeek thinking 模式要求 reasoning_content 必须在后续请求中回传
            rc = msg.get("reasoning_content")
            if rc:
                openai_msg["reasoning_content"] = rc
        # role=tool 时 API 要求至少包含 name 或 tool_call_id
        if role == "tool":
            tool_call_id = msg.get("tool_call_id", "")
            name = msg.get("name", "")
            if not name and tool_call_id:
                name = (
                    find_function_name_by_tool_call_id(messages, tool_call_id)
                    or "function"
                )
            if tool_call_id:
                openai_msg["tool_call_id"] = tool_call_id
            if name:
                openai_msg["name"] = name
        openai_messages.append(openai_msg)
    return openai_messages


def build_ark_responses_input(messages: List[Dict]) -> List[Dict]:
    """将消息列表转为火山方舟 Responses API 的 input 格式。

    每条消息: role + content（content 为数组，元素为 input_text / input_image）。
    """
    input_list = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts = []
        if isinstance(content, str):
            if content.strip():
                parts.append({"type": "input_text", "text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text" and "text" in item:
                    parts.append({"type": "input_text", "text": item["text"]})
                elif item.get("type") == "image_url" and "image_url" in item:
                    url = item["image_url"]
                    image_url = url.get("url", url) if isinstance(url, dict) else url
                    if image_url:
                        parts.append({"type": "input_image", "image_url": image_url})
        else:
            if content:
                parts.append({"type": "input_text", "text": str(content)})
        if parts:
            input_list.append({"role": role, "content": parts})
    return input_list


def extract_prompt_from_messages(messages: List[Dict]) -> str:
    """从消息列表中提取最后一个用户消息的文本内容作为 prompt

    Args:
        messages: 消息列表

    Returns:
        str: 提取的 prompt 文本
    """
    if not messages:
        return ""

    last_message_content = messages[-1].get("content")
    if isinstance(last_message_content, str):
        return last_message_content
    elif isinstance(last_message_content, list):
        text_parts = [
            item.get("text", "")
            for item in last_message_content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        if text_parts:
            return " ".join(text_parts)
    return ""
