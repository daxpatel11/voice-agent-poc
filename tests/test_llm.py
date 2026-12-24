"""OpenAI-compatible provider: request shape, auth header, streaming + tool-call parsing (mock transport)."""

import json

import httpx
import pytest

from voice_agent.llm import LLMError, OpenAICompatibleProvider, TextDelta, ToolCall


def sse(*chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def provider(handler, **kw):
    return OpenAICompatibleProvider(
        base_url="https://llm.example/v1", api_key="k", model="m", transport=httpx.MockTransport(handler), **kw
    )


async def drain(p):
    return [e async for e in p.stream([{"role": "user", "content": "hi"}], [{"type": "function"}])]


async def test_streams_text_and_assembles_fragmented_tool_calls():
    seen = {}

    def handler(request: httpx.Request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=sse(
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo."}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "get_", "arguments": '{"sk'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "offer", "arguments": 'u":"A"}'}}]}}]},
            ),
        )

    events = await drain(provider(handler))
    assert events == [TextDelta("Hel"), TextDelta("lo."), ToolCall("c1", "get_offer", '{"sku":"A"}')]
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["stream"] is True and seen["body"]["model"] == "m" and seen["body"]["tools"]


async def test_custom_auth_header_without_scheme():
    def handler(request):
        assert request.headers["x-api-key"] == "k" and "authorization" not in request.headers
        return httpx.Response(200, content=sse({"choices": [{"delta": {"content": "ok"}}]}))

    assert await drain(provider(handler, auth_header="X-Api-Key", auth_scheme="")) == [TextDelta("ok")]


async def test_http_error_raises_llm_error():
    with pytest.raises(LLMError, match="401"):
        await drain(provider(lambda r: httpx.Response(401, text="bad key")))


def test_missing_key_fails_fast():
    with pytest.raises(LLMError):
        OpenAICompatibleProvider(base_url="https://x", api_key="", model="m")


async def test_reasoning_models_use_low_effort_for_voice_latency():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text="data: [DONE]\n\n")

    llm = OpenAICompatibleProvider(
        base_url="https://x", api_key="k", model="openai/gpt-oss-120b", transport=httpx.MockTransport(handler)
    )
    [e async for e in llm.stream([{"role": "user", "content": "hi"}], [])]
    assert seen["body"]["reasoning_effort"] == "low"


async def test_http_error_keeps_only_provider_error_code():
    body = {"error": {"message": "Rate limit for org_SECRET123", "code": "rate_limit_exceeded"}}
    llm = OpenAICompatibleProvider(
        base_url="https://x", api_key="k", model="m",
        transport=httpx.MockTransport(lambda r: httpx.Response(429, json=body)),
    )
    with pytest.raises(LLMError) as err:
        [e async for e in llm.stream([{"role": "user", "content": "hi"}], [])]
    assert str(err.value) == "LLM HTTP 429 (rate_limit_exceeded)" and err.value.status == 429
