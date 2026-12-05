import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse


def _pass(path: str) -> str:
    try:
        return subprocess.check_output(["pass", "show", path], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def _secret(env_name: str, pass_path: str, default: str = "") -> str:
    """环境变量优先，其次 pass，最后默认值。

    公开部署不依赖 pass：设置对应环境变量即可；本机沿用 pass 的现有习惯不变。
    """
    value = os.environ.get(env_name, "").strip()
    return value or _pass(pass_path) or default


OPENROUTER_API_KEY = _secret("OPENROUTER_API_KEY", "openrouter")
OPENROUTER_BASE_URL = _secret("OPENROUTER_BASE_URL", "openrouter/base-url")
OPENCODE_API_KEY = _secret("OPENCODE_API_KEY", "opencode/go/api-key")  # 2026-09-20 恢复（oc/spark 接入）
KIMI_CODING_PLAN_API_KEY = _secret("KIMI_CODING_PLAN_API_KEY", "kimi/coding-plan/api-key")
# 方舟各账号凭据：api-key（数据面）；账号映射见 docs（coding-plan / agent-plan / pro）
ARK_JIANGYJ_API_KEY = _secret("ARK_JIANGYJ_API_KEY", "volcengine/jiangyj/api-key")
ARK_FEISHU_API_KEY = _secret("ARK_FEISHU_API_KEY", "volcengine/feishu/api-key")
ARK_DOUBAO_API_KEY = _secret("ARK_DOUBAO_API_KEY", "volcengine/doubao/api-key")
USERNAME = _secret("GATEWAY_USERNAME", "jyj/username")
JYJ_API_KEY = _secret("GATEWAY_API_KEY", "jyj/api-key")
CLASH_PROXY_URL = _secret("CLASH_PROXY_URL", "", "http://127.0.0.1:30001")
GEMINI_API_KEY = _secret("GEMINI_API_KEY", "gemini/primary")
DEEPSEEK_API_KEY = _secret("DEEPSEEK_API_KEY", "deepseek")

# CPA（CLIProxyAPI，Codex 订阅代理）数据面 Key。
# 可从 CPA 配置文件读取（仅本机部署），或用 CPA_API_KEY 环境变量直接提供。
_CPA_CONFIG = Path(
    os.environ.get("CPA_CONFIG_PATH", "~/.config/cliproxyapi/config.yaml")
).expanduser()


def _cpa_api_key() -> str:
    try:
        text = _CPA_CONFIG.read_text(encoding="utf-8")
        match = re.search(r'(?m)^  - "([^"]+)"\s*$', text)
        return match.group(1) if match else ""
    except Exception:  # noqa: BLE001
        return ""


CPA_API_KEY = os.environ.get("CPA_API_KEY", "").strip() or _cpa_api_key()

_mysql_url = urlparse(_secret("MYSQL_URL", "mysql"))
DB_USER = _mysql_url.username or "root"
DB_PASSWD = _mysql_url.password or ""

_mongo_url = urlparse(_secret("MONGO_URL", "mongodb"))
MONGO_USER = _mongo_url.username or DB_USER
MONGO_PASSWD = _mongo_url.password or DB_PASSWD

REDIS_PASSWORD = _secret("REDIS_PASSWORD", "redis")


def validate_api_auth(auth_header: str, model: str = "") -> None:
    """网关对外鉴权（chat 与 images 面共用同一套约定）。

    - `agent` 命名空间只接受主 API Key；
    - 其余模型接受 `Bearer sk-<username>` 或主 API Key。
    失败抛 ValueError（调用方转 401）。
    """
    model_key = model.split("/", 1)[1] if "/" in (model or "") else (model or "")
    allowed = {f"Bearer {JYJ_API_KEY}"}
    if model_key != "agent":
        allowed.add(f"Bearer sk-{USERNAME}")
    if auth_header not in allowed:
        raise ValueError("无效的授权密钥")
