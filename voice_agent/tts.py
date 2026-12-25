"""Optional natural voice: a thin proxy to OpenAI text-to-speech.

The browser can't call OpenAI directly with a user's key without exposing it to CORS/CSP issues, so it
posts one sentence at a time here. Nothing is stored; the key is used for one request and never logged.
The default voice path is still the free browser speechSynthesis.
"""

from __future__ import annotations

from typing import AsyncIterator

import httpx
from pydantic import BaseModel, Field

OPENAI_TTS_URL = "https://api.openai.com/v1/audio/speech"
TTS_MODEL = "gpt-4o-mini-tts"
VOICES = ("nova", "shimmer", "coral", "sage", "alloy", "ballad", "ash", "verse")
INSTRUCTIONS = (
    "Voice: a warm, friendly, upbeat American retail associate on a phone call. "
    "Natural conversational pace, a smile in the voice, light and relaxed; never robotic or announcer-like."
)
MAX_TTS_CHARS = 600


class TTSRequest(BaseModel):
    """Body of POST /api/tts: the text to speak (length-capped) and the OpenAI voice name."""
    text: str = Field(min_length=1, max_length=MAX_TTS_CHARS)
    voice: str = "nova"


class TTSError(Exception):
    """Raised when the OpenAI TTS call fails; carries the HTTP status to return to the browser."""
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


async def synthesize(
    text: str, voice: str, api_key: str, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[bytes]:
    """Start the upstream request, raise TTSError before any bytes if it fails, then stream mp3 chunks."""
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(20.0, connect=5.0))
    req = client.build_request(
        "POST",
        OPENAI_TTS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": TTS_MODEL, "voice": voice, "input": text, "instructions": INSTRUCTIONS, "response_format": "mp3"},
    )
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise TTSError(f"Voice service unreachable: {type(exc).__name__}", 502) from exc
    if resp.status_code != 200:
        await resp.aread()
        await resp.aclose()
        await client.aclose()
        status = {401: 401, 403: 401, 429: 429}.get(resp.status_code, 502)
        raise TTSError(f"Voice service error ({resp.status_code})", status)

    async def body() -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    return body()
