import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse


def _pass(path: str) -> str:
    try:
        return subprocess.check_output(["pass", "show", path], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


OPENROUTER_API_KEY = _pass("openrouter")
OPENROUTER_BASE_URL = _pass("openrouter/base-url")
OPENCODE_API_KEY = _pass("opencode/go/api-key")  # 2026-09-20 恢复（oc/spark 接入）
KIMI_CODING_PLAN_API_KEY = _pass("kimi/coding-plan/api-key")
# 方舟各账号凭据：volcengine/<账号>/access-key-id+secret-access-key（管控面 AK/SK）+ api-key（数据面）
# 账号：jiangyj=CodingPlan Lite、doubao=AgentPlan Medium、feishu=CodingPlan Pro
ARK_JIANGYJ_API_KEY = _pass("volcengine/jiangyj/api-key")
ARK_FEISHU_API_KEY = _pass("volcengine/feishu/api-key")
ARK_DOUBAO_API_KEY = _pass("volcengine/doubao/api-key")
USERNAME = _pass("jyj/username")
JYJ_API_KEY = _pass("jyj/api-key")
CLASH_PROXY_URL = "http://127.0.0.1:30001"
GEMINI_API_KEY = _pass("gemini/primary")
RAWCHAT_BASE_URL = _pass("rawchat/codex/base-url")
RAWCHAT_API_KEY = _pass("rawchat/codex/api-key")
AICODEMIRROR_BASE_URL = _pass("aicodemirror/base-url")
AICODEMIRROR_API_KEY = _pass("aicodemirror/api-key")
DEEPSEEK_API_KEY = _pass("deepseek")

# CPA（CLIProxyAPI，OpenAI Codex 订阅代理）数据面内部 Key。
# 凭据只存在于 root-only 配置（/opt/compose/cliproxyapi/config.yaml），网关进程以 root 运行，
# 故进程启动时从该文件读取，不入本仓库（延续 cpa_proxy 的安全约定）。
_CPA_CONFIG = Path("/opt/compose/cliproxyapi/config.yaml")


def _cpa_api_key() -> str:
    try:
        text = _CPA_CONFIG.read_text(encoding="utf-8")
        match = re.search(r'(?m)^  - "([^"]+)"\s*$', text)
        return match.group(1) if match else ""
    except Exception:  # noqa: BLE001
        return ""


CPA_API_KEY = _cpa_api_key()

_mysql_url = urlparse(_pass("mysql"))
DB_USER = _mysql_url.username or "root"
DB_PASSWD = _mysql_url.password or ""

_mongo_url = urlparse(_pass("mongodb"))
MONGO_USER = _mongo_url.username or DB_USER
MONGO_PASSWD = _mongo_url.password or DB_PASSWD

REDIS_PASSWORD = _pass("redis")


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
