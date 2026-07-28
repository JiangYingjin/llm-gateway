import json, logging, time
from typing import Iterator, Tuple
import requests
from ..settings import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_REFERER, OPENROUTER_TITLE, USD_TO_CNY_EXCHANGE_RATE
from ..redis import rd
from ..logging.stream_log import write_async as write_raw_stream_log
from .base import error_yield, stream_log, try_error_body, CHUNK_CONTENT, CHUNK_REASONING

logger = logging.getLogger(__name__)


class OpenRouterProvider:

    def __init__(self, messages, tools=None, tool_choice="auto", attribution_headers=None):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice
        self.attribution_headers = attribution_headers or {}

    def generate(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        yield from self._generate_with_retry(config)

    def _generate_once(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}
        headers.update(self.attribution_headers)
        model = config.get("model_name") or config.get("openrouter_model_name", "")
        body = {"model": model, "messages": self.messages}
        if self.tools:
            body["tools"] = self.tools
        if self.tool_choice:
            body["tool_choice"] = self.tool_choice
        for k in ("max_tokens", "temperature", "reasoning", "modalities", "stop", "extra_body"):
            if k in config:
                body[k] = config[k]
        stream = config.get("stream", True)
        if stream:
            body["stream"] = True

        _request_id = config.get("_request_id", "")
        _cancel = config.get("_stream_cancel_context", {}).get("cancel")
        resp = requests.post(f"{OPENROUTER_BASE_URL}/chat/completions", headers=headers, json=body, stream=stream, timeout=120)
        write_raw_stream_log(model=model, request_body=body, model_name=model, status_code=resp.status_code, request_id=_request_id)

        if resp.status_code != 200:
            err_body = try_error_body(resp)
            yield from error_yield(f"OpenRouter API error: {resp.status_code} {err_body}")
            return

        if not stream:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            usage = data.get("usage", {})
            usage["cost_details"] = self._parse_cost(data)
            text = msg.get("content") or ""
            tc = msg.get("tool_calls")
            if tc:
                yield (tc, CHUNK_TOOL_CALLS, usage)
            else:
                yield (text, CHUNK_CONTENT, usage)
            return

        for line in resp.iter_lines():
            if _cancel and _cancel.is_set():
                resp.close()
                return
            if not line:
                continue
            line = line.decode()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices", [])
            if not choices:
                continue
            c = choices[0]
            delta = c.get("delta", {})
            finish = c.get("finish_reason")
            usage = event.get("usage")

            text = delta.get("content") or ""
            reasoning = delta.get("reasoning") or ""
            tc = delta.get("tool_calls")

            if finish == "stop" and usage:
                usage["cost_details"] = self._parse_cost(event)

            if tc:
                yield (tc, CHUNK_TOOL_CALLS, usage)
            elif reasoning and not text:
                yield (reasoning, CHUNK_REASONING, usage)
            elif text:
                yield (text, CHUNK_CONTENT, usage)

    def _parse_cost(self, data: dict) -> dict:
        cost = {}
        native = data.get("native_invoice", {})
        if native:
            cost = {
                "upstream_inference_cost": native.get("total_cost", 0),
                "upstream_inference_prompt_cost": native.get("prompt_cost", 0),
                "upstream_inference_completions_cost": native.get("completion_cost", 0),
            }
        try:
            rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
        except Exception:
            rate = USD_TO_CNY_EXCHANGE_RATE
        if cost:
            cost["upstream_inference_cost_cny"] = cost.get("upstream_inference_cost", 0) * rate
        return cost

    def _generate_with_retry(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        for attempt in range(3):
            try:
                yield from self._generate_once(config)
                return
            except requests.exceptions.RequestException as e:
                if attempt < 2:
                    time.sleep(1)
                    continue
                yield from error_yield(f"OpenRouter request failed: {e}")
                return
