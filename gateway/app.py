import asyncio
import concurrent.futures
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.routing import Route, WebSocketRoute
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from . import chat_completions, list_models, codex_models, client_catalog, healthz, readyz
from .config_validation import run_validation
from .token_counter import count_tokens

# P6：启动期静态/语义配置校验。外部上游可达性仍属于运行时健康状态，
# 不在此处检查，避免把临时网络故障误判为配置错误。
run_validation(strict=True)
from .http_client import close_all
from .vector import embeddings, rerank
from .adapters.anthropic import anthropic_messages, anthropic_count_tokens
from .adapters.responses import openai_responses
from .adapters.images import images_generations, images_edits
from .adapters.ocr import ocr
from .adapters.cpa_proxy import cpa_proxy, cpa_websocket

# 原生异步架构：provider 层全部为 async 生成器（httpx.AsyncClient / genai aio），
# event loop 直接承载高并发流式请求，不再需要大线程池桥接。
# 仅保留一个小线程池供 asyncio.to_thread 使用（mem0 检索、路由期 Redis 读、
# 非流式最终日志落库等少量同步 IO），避免每次 to_thread 新建线程的开销。
SYNC_POOL_MAX_WORKERS = 32


@asynccontextmanager
async def lifespan(app):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(
        max_workers=SYNC_POOL_MAX_WORKERS, thread_name_prefix="gw-sync"))
    try:
        yield
    finally:
        # 关闭按 proxy 分组的共享 httpx 连接池，优雅释放 keep-alive 连接
        await close_all()
        # 关闭 WS 连接池（PROP-082/084）：进程退出时清理 Codex WS 长连接
        from .providers.ws_transport import WS_POOL
        WS_POOL.clear()


routes = [
    Route("/healthz", healthz, methods=["GET"]),
    Route("/readyz", readyz, methods=["GET"]),
    Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    Route("/chat/completions", chat_completions, methods=["POST"]),
    Route("/v1/models", list_models, methods=["GET"]),
    Route("/v1/catalogs/{catalog_id:str}", client_catalog, methods=["GET"]),
    Route("/v1/embeddings", embeddings, methods=["POST"]),
    Route("/embeddings", embeddings, methods=["POST"]),
    Route("/v1/rerank", rerank, methods=["POST"]),
    Route("/rerank", rerank, methods=["POST"]),
    # OCR：文件/图片 → 逐页文本，当前落 DeepSeek 官方 /v1/tools/ocr（按页计费）。
    Route("/v1/ocr", ocr, methods=["POST"]),
    Route("/ocr", ocr, methods=["POST"]),
    Route("/v1/responses", openai_responses, methods=["POST"]),
    Route("/responses", openai_responses, methods=["POST"]),
    # Images API（openai-images 协议）：Codex 客户端把 image_gen.imagegen 落成
    # POST {provider.base_url}/images/generations|edits；base_url 指向 /codex 时即 /codex/images/*。
    # 同时保留 OpenAI 标准 /v1 面，供 codex-imagegen / 标准 SDK 直接用。
    Route("/v1/images/generations", images_generations, methods=["POST"]),
    Route("/images/generations", images_generations, methods=["POST"]),
    Route("/v1/images/edits", images_edits, methods=["POST"]),
    Route("/images/edits", images_edits, methods=["POST"]),
    Route("/codex/images/generations", images_generations, methods=["POST"]),
    Route("/codex/v1/images/generations", images_generations, methods=["POST"]),
    Route("/codex/images/edits", images_edits, methods=["POST"]),
    Route("/codex/v1/images/edits", images_edits, methods=["POST"]),
    # /codex：网关原生 Codex 面（PROP-085「双 Codex 面」）。
    # 模型列表由 CODEX_MODEL_SLUGS 白名单控制；模型走网关路由（含 codex-cpa 等）。
    # Codex 客户端 base_url 指向 http://<host>/codex 时，会请求 /codex/models 与 /codex/responses。
    Route("/codex/models", codex_models, methods=["GET"]),
    Route("/codex/v1/models", codex_models, methods=["GET"]),
    Route("/codex/responses", openai_responses, methods=["POST"]),
    Route("/codex/v1/responses", openai_responses, methods=["POST"]),
    Route("/codex/chat/completions", chat_completions, methods=["POST"]),
    Route("/codex/v1/chat/completions", chat_completions, methods=["POST"]),
    # /cpa：CLIProxyAPI（CPA）数据面透明代理（原挂在 /codex，2026-09-14 让位给网关原生面）。
    WebSocketRoute("/cpa/{path:path}", cpa_websocket),
    # CPA OpenAI-compatible数据面：保持任意路径/方法透传，观测在适配器旁路完成。
    Route("/cpa/{path:path}", cpa_proxy,
          methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]),
    Route("/v1/messages", anthropic_messages, methods=["POST"]),
    Route("/v1/messages/count_tokens", anthropic_count_tokens, methods=["POST"]),
    Route("/v1/count_tokens", count_tokens, methods=["POST"]),
]

middleware = [Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])]
app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
