import json, logging
from typing import Iterator, Tuple
import requests
from ..settings import ARK_API_KEY, ARK_BASE_URL, USD_TO_CNY_EXCHANGE_RATE
from ..messages import build_openai_compatible_messages, build_ark_responses_input
from ..logging.stream_log import write_async as write_raw_stream_log
from ..redis import rd
from .base import error_yield, stream_log, try_error_body, CHUNK_CONTENT, CHUNK_REASONING

logger = logging.getLogger(__name__)


class ArkProvider:

    def __init__(self, messages, tools=None, tool_choice="auto"):
        self.messages = messages
        self.tools = tools
        self.tool_choice = tool_choice

    def generate(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        yield from self._generate_with_retry(config)

    def _generate_once(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        headers = {"Authorization": f"Bearer {ARK_API_KEY}", "Content-Type": "application/json"}
        model = config.get("model_name", "")
        body = {"model": model, "messages": build_openai_compatible_messages(self.messages)}
        for k in ("max_tokens", "max_output_tokens", "temperature", "thinking", "stop"):
            if k in config:
                body[k] = config[k]
        body["stream"] = True

        _request_id = config.get("_request_id", "")
        _cancel = config.get("_stream_cancel_context", {}).get("cancel")
        resp = requests.post(f"{ARK_BASE_URL}/chat/completions", headers=headers, json=body, stream=True, timeout=120)
        write_raw_stream_log(model=model, request_body=body, model_name=model, status_code=resp.status_code, request_id=_request_id)

        if resp.status_code != 200:
            yield from error_yield(f"Ark API error: {resp.status_code} {try_error_body(resp)}")
            return

        usage_info = None
        try:
            rate = float(rd.get("ExchangeRate.USD/CNY") or USD_TO_CNY_EXCHANGE_RATE)
        except Exception:
            rate = USD_TO_CNY_EXCHANGE_RATE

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
                if usage_info:
                    pricing = config.get("pricing")
                    if pricing:
                        usage_info["cost_breakdown"] = pricing(usage_info.get("prompt_tokens", 0), usage_info.get("completion_tokens", 0))
                    yield ("", CHUNK_CONTENT, usage_info)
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
            text = delta.get("content", "")

            if "usage" in event:
                usage_info = event["usage"]
                pricing = config.get("pricing")
                if pricing and usage_info:
                    usage_info["cost_breakdown"] = pricing(usage_info.get("prompt_tokens", 0), usage_info.get("completion_tokens", 0))

            if text:
                yield (text, CHUNK_CONTENT, usage_info)

    def _generate_with_retry(self, config: dict) -> Iterator[Tuple[dict, str, dict]]:
        for attempt in range(3):
            try:
                yield from self._generate_once(config)
                return
            except requests.exceptions.RequestException as e:
                if attempt < 2:
                    import time
                    time.sleep(1)
                    continue
                yield from error_yield(f"Ark request failed: {e}")
                return
