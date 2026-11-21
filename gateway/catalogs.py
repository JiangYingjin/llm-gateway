"""客户端可见模型目录，与网关模型路由定义分离。

路由能力由 settings.MODEL_CONFIGS / MODEL_ALIASES 管理；本模块只声明
部署侧客户端需要展示的模型及其默认用途，不包含服务地址或凭据。
"""

import json
import os
from pathlib import Path

from .settings import MODEL_ALIASES, MODEL_CONFIGS, resolve_alias

# 目录数据可由部署侧配置覆盖（唯一真相由 `agent-models` 维护）。
# 文件缺失时使用下面的内置默认值，保证网关不会因为少了配置文件而起不来。
CATALOG_DATA_PATH = Path(
    os.environ.get(
        "LLM_GATEWAY_CATALOG_DATA",
        str(Path(__file__).resolve().parent.parent / "config" / "catalogs.json"),
    )
)

_DEFAULT_JCHAT_CATALOG = {
    "id": "jchat",
    "models": [
        "ds/flash:none",
        "dsv4f",
        "luna-fast",
        "or/gemini-flash-latest",
        "think",
        "think:or",
        "lite-preview",
        "lite-preview:or",
        "lite",
        "lite:or",
    ],
    "default_model": "ds/flash:none",
    "long_text_model": "dsv4f",
    "group_session_model": "dsv4f",
    "session_title_model": "ds/flash:none",
}


def _load_jchat_catalog() -> dict:
    try:
        text = CATALOG_DATA_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return dict(_DEFAULT_JCHAT_CATALOG)
    except OSError as exc:
        raise ValueError(f"无法读取目录配置 {CATALOG_DATA_PATH}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"目录配置不是合法 JSON {CATALOG_DATA_PATH}: {exc}") from exc
    catalog = data.get("jchat") if isinstance(data, dict) else None
    if not isinstance(catalog, dict):
        raise ValueError(f"目录配置缺少 jchat 节: {CATALOG_DATA_PATH}")
    merged = {"id": "jchat", **{k: v for k, v in catalog.items() if k != "id"}}
    return merged


JCHAT_CATALOG = _load_jchat_catalog()

def _is_registered_model(model_id: str) -> bool:
    resolved = resolve_alias(model_id)
    return model_id in MODEL_CONFIGS or model_id in MODEL_ALIASES or resolved in MODEL_CONFIGS


def validate_catalog(catalog: dict) -> None:
    model_ids = catalog.get("models")
    if not isinstance(model_ids, list) or not model_ids:
        raise ValueError(f"模型目录 {catalog.get('id')} 必须包含非空 models 列表")
    if len(model_ids) != len(set(model_ids)):
        raise ValueError(f"模型目录 {catalog.get('id')} 包含重复模型 ID")
    unknown = [model_id for model_id in model_ids if not _is_registered_model(model_id)]
    if unknown:
        raise ValueError(f"模型目录 {catalog.get('id')} 引用了未注册模型: {unknown}")
    for field in (
        "default_model",
        "long_text_model",
        "group_session_model",
        "session_title_model",
    ):
        model_id = catalog.get(field)
        if model_id is not None and model_id not in model_ids:
            raise ValueError(f"模型目录 {catalog.get('id')} 的 {field} 不在 models 中: {model_id}")


validate_catalog(JCHAT_CATALOG)


def get_catalog(catalog_id: str) -> dict | None:
    if catalog_id != JCHAT_CATALOG["id"]:
        return None
    return {**JCHAT_CATALOG, "models": list(JCHAT_CATALOG["models"])}
