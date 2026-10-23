"""客户端可见模型目录，与网关模型路由定义分离。

路由能力由 settings.MODEL_CONFIGS / MODEL_ALIASES 管理；本模块只声明
部署侧客户端需要展示的模型及其默认用途，不包含服务地址或凭据。
"""

from .settings import MODEL_ALIASES, MODEL_CONFIGS, resolve_alias


JCHAT_CATALOG = {
    "id": "jchat",
    "models": [
        "ds/flash:none",
        "dsv4f",
        "luna-fast",
        "flash",
        "flash:or",
        "think",
        "think:or",
        "dsv4-pro",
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

# 保留既有 /v1/models 前置顺序，避免本次增加客户端目录改变其他客户端默认选择。
MODEL_LIST_PRIORITY = [
    "flash", "flash:or", "think", "think:or", "dsv4-flash", "dsv4-pro",
    "lite-preview", "lite-preview:or", "lite", "lite:or",
]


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
