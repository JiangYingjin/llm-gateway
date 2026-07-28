import subprocess


def _pass(path: str) -> str:
    return subprocess.check_output(["pass", "show", path], stderr=subprocess.DEVNULL).decode().strip()


OPENROUTER_API_KEY = _pass("openrouter")
OPENROUTER_BASE_URL = _pass("openrouter/base-url")
ARK_API_KEY = _pass("ark/api-key")
USERNAME = _pass("jyj/username")
JYJ_API_KEY = _pass("jyj/api-key")
CLASH_PROXY_URL = "http://127.0.0.1:30001"
GEMINI_API_KEY = _pass("gemini/primary")
DB_USER = "root"
DB_PASSWD = "frji270801"
