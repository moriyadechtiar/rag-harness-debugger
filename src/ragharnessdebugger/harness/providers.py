"""Live reader and Jev clients with explicit transport retry boundaries."""

import asyncio
import os
import time

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletion

from .clients import RequestNotAccepted, RequestOutcomeUnknown
from .core import AdapterResponse, ToolCall, UsageRecord, canonical_json

READER_ENDPOINTS = {
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1/"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
}


def chat_arguments(request):
    """Translate the recorded request into the OpenAI-compatible chat wire format."""
    if request.endpoint != "chat.completions":
        raise RequestNotAccepted("Reader endpoint must be chat.completions")
    body = {
        "model": request.model,
        "messages": [message.to_dict() for message in request.messages],
        "max_completion_tokens": request.output_token_cap,
    }
    for key, value in (
        ("temperature", request.temperature),
        ("seed", request.seed),
        ("reasoning_effort", request.reasoning_setting),
    ):
        if value is not None:
            body[key] = value
    if request.schema():
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.schema_name,
                "strict": True,
                "schema": request.schema(),
            },
        }
    if request.tools():
        body.update(tools=request.tools(), tool_choice="required", parallel_tool_calls=False)
    extra = request.provider_parameters()
    if set(extra) & set(body):
        raise RequestNotAccepted("Provider parameters cannot override recorded request fields")
    if extra:
        body["extra_body"] = extra
    return body


def normalized_usage(raw, spec=None):
    """Preserve the paper adapter's token accounting; confirmed means counts were reported."""
    usage = raw.get("usage") or {}
    confirmed = any(
        isinstance(usage.get(k), int) for k in ("input_tokens", "prompt_tokens")
    ) and any(isinstance(usage.get(k), int) for k in ("output_tokens", "completion_tokens"))
    incoming = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
    outgoing = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    output_details = (
        usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    )
    cached = int(input_details.get("cached_tokens", 0) or 0)
    reasoning = int(output_details.get("reasoning_tokens", 0) or 0)
    total = usage.get("total_tokens")
    if isinstance(total, int) and total > incoming + outgoing:
        hidden = total - incoming - outgoing
        outgoing += hidden
        reasoning = max(reasoning, hidden)
    cost = usage.get("cost")
    if cost is None:
        cost = 0.0
        if spec is not None:
            cost = (
                max(0, incoming - cached) * spec.input_per_million_usd
                + cached * spec.cached_input_per_million_usd
                + outgoing * spec.output_per_million_usd
                + (
                    0
                    if spec.reasoning_in_output_cap
                    else reasoning * (spec.reasoning_per_million_usd or spec.output_per_million_usd)
                )
            ) / 1_000_000
    return UsageRecord(incoming, cached, outgoing, reasoning, 0, float(cost), confirmed)


class LiveClients:
    """Two reader routes and OpenRouter Jev; credentials never enter trace records.

    SDK retries are disabled. Only explicit rate-limit rejections and failures to
    establish a connection are retried. Read/write timeouts and server failures have
    an unknown outcome and require reconciliation before a new request is sent.
    """

    def __init__(self, config, *, environ=None, transport=None, sleep=asyncio.sleep):
        env = os.environ if environ is None else environ
        providers = {model.provider for model in config.models.models}
        unsupported = providers - READER_ENDPOINTS.keys()
        if unsupported:
            raise ValueError(f"Live clients support openai and gemini; got {sorted(unsupported)}")
        needed = [READER_ENDPOINTS[p][0] for p in sorted(providers)] + ["OPENROUTER_API_KEY"]
        missing = [key for key in needed if not env.get(key)]
        if missing:
            raise ValueError(
                "Set these environment variables before a live run: " + ", ".join(missing)
            )
        self.specs = {(m.provider, m.model): m for m in config.models.models}
        self.attempts = config.protocol.max_transport_attempts
        self.sleep = sleep
        self.http = httpx.AsyncClient(transport=transport, follow_redirects=False)
        self.readers = {
            provider: AsyncOpenAI(
                api_key=env[READER_ENDPOINTS[provider][0]],
                base_url=READER_ENDPOINTS[provider][1],
                max_retries=0,
                http_client=self.http,
            )
            for provider in providers
        }
        self.jev_key = env["OPENROUTER_API_KEY"]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.http.aclose()

    async def _retry(self, call, label):
        for attempt in range(self.attempts):
            delay = min(2**attempt, 8)
            try:
                return await call()
            except (APIStatusError, httpx.HTTPStatusError) as exc:
                response = exc.response
                status = response.status_code
                if status == 429:
                    if attempt + 1 == self.attempts:
                        raise RequestNotAccepted(
                            f"{label}: rate limit after {self.attempts} attempts; resume this run later"
                        ) from None
                    try:
                        delay = min(30, max(delay, float(response.headers.get("retry-after", "0"))))
                    except ValueError:
                        pass
                elif 400 <= status < 500 and status != 408:
                    raise RequestNotAccepted(
                        f"{label}: HTTP {status}; check credentials, credits and the configured model"
                    ) from None
                else:
                    raise RequestOutcomeUnknown(
                        f"{label}: HTTP {status}; request outcome is unknown"
                    ) from None
            except (APIConnectionError, httpx.TransportError) as exc:
                cause = exc.__cause__ if isinstance(exc, APIConnectionError) else exc
                if not isinstance(
                    cause, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
                ):
                    raise RequestOutcomeUnknown(
                        f"{label}: transport interrupted; request outcome is unknown"
                    ) from None
                if attempt + 1 == self.attempts:
                    raise RequestNotAccepted(
                        f"{label}: could not connect; resume this run later"
                    ) from None
            except (APIError, ValueError):
                raise RequestOutcomeUnknown(
                    f"{label}: provider reply could not be decoded; request outcome is unknown"
                ) from None
            await self.sleep(delay)
        raise AssertionError("Transport attempts must be positive")

    async def reader(self, request):
        spec = self.specs.get((request.provider, request.model))
        if spec is None:
            raise RequestNotAccepted("Reader request does not match the configured provider/model")
        arguments = chat_arguments(request)
        started = time.monotonic()
        response = await self._retry(
            lambda: self.readers[request.provider].chat.completions.create(
                **arguments, timeout=request.timeout_seconds
            ),
            request.provider,
        )
        if not isinstance(response, ChatCompletion):
            raise RequestOutcomeUnknown(
                f"{request.provider}: expected a JSON chat completion; request outcome is unknown"
            )
        try:
            return self._reader_response(request, response.model_dump(mode="json"), spec, started)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise RequestOutcomeUnknown(
                f"{request.provider}: malformed chat completion; request outcome is unknown"
            ) from None

    def _reader_response(self, request, raw, spec, started):
        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        text = message.get("content")
        tool = None
        calls = message.get("tool_calls") or []
        if len(calls) == 1 and calls[0].get("type") == "function":
            function = calls[0]["function"]
            tool = ToolCall(function["name"], function["arguments"])
        status = (
            "refusal"
            if message.get("refusal")
            else "truncated"
            if choice.get("finish_reason") == "length"
            else "ok"
            if text or tool
            else "empty_response"
        )
        return AdapterResponse(
            status,
            canonical_json(raw),
            text,
            tool,
            normalized_usage(raw, spec),
            request.model,
            raw.get("model"),
            (time.monotonic() - started) * 1000,
            raw.get("id"),
        )

    async def jev(self, request):
        # A fixed origin prevents an altered request from sending the OpenRouter key elsewhere.
        if request.endpoint != "https://openrouter.ai/api/alpha/decisions":
            raise RequestNotAccepted("Jev endpoint must be the OpenRouter Decisions API")
        started = time.monotonic()

        async def call():
            response = await self.http.post(
                request.endpoint,
                json=request.wire_body(),
                headers={"Authorization": "Bearer " + self.jev_key},
                timeout=request.timeout_seconds,
            )
            response.raise_for_status()
            return response

        response = await self._retry(call, "Jev")
        try:
            raw = response.json()
        except ValueError:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        return AdapterResponse(
            "ok" if isinstance(raw.get("answers"), dict) else "invalid_response",
            response.text,
            None,
            None,
            normalized_usage(raw),
            request.model,
            raw.get("model"),
            (time.monotonic() - started) * 1000,
            raw.get("id"),
        )
