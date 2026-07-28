import json

from .settings import MODEL_CONFIGS, MODEL_ALIASES, resolve_alias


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
