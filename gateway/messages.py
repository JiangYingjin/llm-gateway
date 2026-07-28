import json
import functools
from typing import Any, Dict, List

from .settings import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias

_GEMINI_PARAMS_FORBIDDEN = frozenset({"$schema", "$defs", "additional_properties", "additionalProperties"})


def _strip_gemini_forbidden_params(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_gemini_forbidden_params(v) for k, v in obj.items()
                if not (k.startswith("$") or k in _GEMINI_PARAMS_FORBIDDEN)}
    if isinstance(obj, list):
        return [_strip_gemini_forbidden_params(x) for x in obj]
    return obj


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


def extract_prompt_from_messages(messages):
    texts = []
    for m in reversed(messages):
        if m.get("role") in ("user", "system"):
            content = m.get("content", "")
            texts.append(content if isinstance(content, str) else json.dumps(content))
            if texts:
                break
    return texts[0] if texts else ""


def build_gemini_contents(messages):
    from google.genai import types as t
    contents = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            continue
        parts = []
        if isinstance(content, str):
            parts.append(t.Part(text=content))
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(t.Part(text=item.get("text", "")))
                    elif item.get("type") == "image_url":
                        url = item.get("image_url", {}).get("url", "")
                        if url.startswith("data:"):
                            mime, b64 = url.split(",", 1)
                            mime = mime.split(":")[1].split(";")[0]
                            parts.append(t.Part(inline_data=t.Blob(mime_type=mime, data=base64.b64decode(b64))))
                        else:
                            parts.append(t.Part(inline_data=t.Blob(mime_type="image/png", data=requests.get(url).content)))
                elif isinstance(item, str):
                    parts.append(t.Part(text=item))
        if parts:
            role_map = {"user": "user", "assistant": "model"}
            contents.append(t.Content(role=role_map.get(role, "user"), parts=parts))
    return contents


def build_openai_compatible_messages(messages):
    oai = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        texts.append(item.get("text", ""))
                    elif item.get("type") == "image_url":
                        texts.append(json.dumps(item.get("image_url", {})))
                else:
                    texts.append(str(item))
            content = "\n".join(texts)
        oai.append({"role": role, "content": content})
    return oai


def build_ark_responses_input(messages):
    items = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    texts.append(item.get("text", ""))
            content = "\n".join(texts)
        items.append({"role": role, "content": content or ""})
    return items
