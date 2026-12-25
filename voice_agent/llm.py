"""LLM provider abstraction over the OpenAI-compatible Chat Completions streaming API."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol, Sequence, Union

import httpx


@dataclass(frozen=True)
class TextDelta:
    """A chunk of streamed reply text from the LLM."""
    text: str


@dataclass(frozen=True)
class ToolCall:
    """A complete tool call the LLM wants to make (arguments already assembled from streamed fragments)."""
    id: str
    name: str
    arguments: str  # raw JSON string from the model

    def parsed_args(self) -> dict[str, Any]:
        try:
            value = json.loads(self.arguments or "{}")
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}


LLMEvent = Union[TextDelta, ToolCall]


class LLMError(Exception):
    """Raised when the LLM provider fails; message holds only the status and provider error code (no raw body)."""
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _error_code(body: bytes) -> str:
    """Only the provider's short error code: raw bodies can carry account/org identifiers we don't log."""
    try:
        err = json.loads(body).get("error") or {}
        code = err.get("code") or err.get("type") if isinstance(err, dict) else None
    except (ValueError, AttributeError):
        code = None
    return code if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", code) else "unknown"


class LLMProvider(Protocol):
    """Interface every LLM must implement: stream(messages, tools) yields TextDelta / ToolCall events."""
    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]: ...


class OpenAICompatibleProvider:
    """Works with OpenAI, Azure OpenAI-compatible gateways, Groq, Gemini (OpenAI endpoint), vLLM, etc."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        auth_header: str = "Authorization",
        auth_scheme: str = "Bearer",
        timeout: float = 30.0,
        temperature: float = 0.4,
        max_tokens: int = 250,
        transport: httpx.AsyncBaseTransport | None = None,
        provider_id: str = "custom",
    ):
        if not api_key:
            raise LLMError("LLM_API_KEY is not set")
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {
            auth_header: f"{auth_scheme} {api_key}".strip() if auth_scheme else api_key,
            "Content-Type": "application/json",
        }
        self._model = model
        self.provider_id = provider_id
        self.model = model
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._transport = transport

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._model.startswith(("openai/gpt-oss", "gpt-oss")) or self._model == "sarvam-105b":
            # Reasoning models: keep thinking short for voice latency; reasoning tokens count toward the limit.
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = self._max_tokens + 1000
        if tools:
            payload["tools"] = tools
        pending: dict[int, dict[str, str]] = {}
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            async with client.stream("POST", self._url, headers=self._headers, json=payload) as resp:
                if resp.status_code >= 400:
                    raise LLMError(
                        f"LLM HTTP {resp.status_code} ({_error_code(await resp.aread())})", status=resp.status_code
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield TextDelta(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            slot = pending.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
        for index in sorted(pending):
            slot = pending[index]
            yield ToolCall(id=slot["id"] or f"call_{index}", name=slot["name"], arguments=slot["arguments"])


class FakeLLM:
    """Test double: replays scripted rounds and records what it was sent. Never touches the network."""

    provider_id = "fake"
    model = "fake"

    def __init__(self, rounds: Sequence[Sequence[LLMEvent]]):
        self._rounds = list(rounds)
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        self.calls.append([dict(m) for m in messages])
        if not self._rounds:
            raise LLMError("FakeLLM ran out of scripted rounds")
        for event in self._rounds.pop(0):
            yield event
