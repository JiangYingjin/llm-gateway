from starlette.applications import Starlette
from starlette.routing import Route
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from llm_gateway import chat_completions, list_models
from llm_gateway.token_counter import count_tokens
from llm_gateway.adapters.anthropic import anthropic_messages, anthropic_count_tokens
from llm_gateway.adapters.responses import openai_responses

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
app = Starlette(routes=routes, middleware=middleware)
