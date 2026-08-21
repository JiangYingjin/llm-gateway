import asyncio
import concurrent.futures
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.routing import Route
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from . import chat_completions, list_models
from .token_counter import count_tokens
from .adapters.anthropic import anthropic_messages, anthropic_count_tokens
from .adapters.responses import openai_responses

# 同步阻塞调用（LLM SDK、上游 HTTP）统一放入大线程池，避免堵住 event loop。
# 每个 worker 一个 256 线程池，2 worker 提供 ≥512 并发位（128 并发目标留 4 倍余量，
# 覆盖流式长连接长时间占用线程的场景）。anyio.to_thread / run_in_threadpool / StreamingResponse
# 的 iterate_in_threadpool 均使用 loop 的 default executor，故在此统一设置。
SYNC_POOL_MAX_WORKERS = 256


@asynccontextmanager
async def lifespan(app):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(
        max_workers=SYNC_POOL_MAX_WORKERS, thread_name_prefix="gw-sync"))
    yield


routes = [
    Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    Route("/chat/completions", chat_completions, methods=["POST"]),
    Route("/v1/models", list_models, methods=["GET"]),
    Route("/v1/responses", openai_responses, methods=["POST"]),
    Route("/responses", openai_responses, methods=["POST"]),
    Route("/v1/messages", anthropic_messages, methods=["POST"]),
    Route("/v1/messages/count_tokens", anthropic_count_tokens, methods=["POST"]),
    Route("/v1/count_tokens", count_tokens, methods=["POST"]),
]

middleware = [Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])]
app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
