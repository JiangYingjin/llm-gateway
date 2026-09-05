import subprocess
from urllib.parse import urlparse


def _pass(path: str) -> str:
    try:
        return subprocess.check_output(["pass", "show", path], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


OPENROUTER_API_KEY = _pass("openrouter")
OPENROUTER_BASE_URL = _pass("openrouter/base-url")
OPENCODE_API_KEY = _pass("opencode/go/api-key")
# 方舟各账号凭据：volcengine/<账号>/access-key-id+secret-access-key（管控面 AK/SK）+ api-key（数据面）
# 账号：jiangyj=CodingPlan Lite、doubao=AgentPlan Medium、feishu=CodingPlan Pro、zdht=公司（无管控面，2026-09-05 订阅失效已停用）
ARK_JIANGYJ_API_KEY = _pass("volcengine/jiangyj/api-key")
ARK_FEISHU_API_KEY = _pass("volcengine/feishu/api-key")
ARK_DOUBAO_API_KEY = _pass("volcengine/doubao/api-key")
# ZDHT_API_KEY = _pass("volcengine/zdht/api-key")  # zdht 账号停用（2026-09-05）
USERNAME = _pass("jyj/username")
JYJ_API_KEY = _pass("jyj/api-key")
CLASH_PROXY_URL = "http://127.0.0.1:30001"
GEMINI_API_KEY = _pass("gemini/primary")
RAWCHAT_BASE_URL = _pass("rawchat/codex/base-url")
RAWCHAT_API_KEY = _pass("rawchat/codex/api-key")
AICODEMIRROR_BASE_URL = _pass("aicodemirror/base-url")
AICODEMIRROR_API_KEY = _pass("aicodemirror/api-key")
DEEPSEEK_API_KEY = _pass("deepseek")

_mysql_url = urlparse(_pass("mysql"))
DB_USER = _mysql_url.username or "root"
DB_PASSWD = _mysql_url.password or ""

_mongo_url = urlparse(_pass("mongodb"))
MONGO_USER = _mongo_url.username or DB_USER
MONGO_PASSWD = _mongo_url.password or DB_PASSWD

REDIS_PASSWORD = _pass("redis")
