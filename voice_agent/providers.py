"""LLM providers a user may pick in the browser ("bring your own key").

Base URLs are fixed server-side: the browser only chooses a preset id, so the server can't be turned
into a proxy to arbitrary hosts (SSRF). The user's key is used for one request and never stored or logged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderPreset:
    """An LLM vendor the user can pick in Settings (BYOK): fixed base URL, auth header and default model."""
    id: str
    label: str
    base_url: str
    default_model: str
    key_url: str
    needs_key: bool = True


PRESETS: dict[str, ProviderPreset] = {
    p.id: p
    for p in [
        ProviderPreset("openai", "OpenAI", "https://api.openai.com/v1", "gpt-4o-mini", "https://platform.openai.com/api-keys"),
        ProviderPreset("groq", "Groq (free tier)", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "https://console.groq.com/keys"),
        ProviderPreset(
            "gemini",
            "Google Gemini (free tier)",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "gemini-2.0-flash",
            "https://aistudio.google.com/apikey",
        ),
        ProviderPreset(
            "sarvam",
            "Sarvam AI (free credits)",
            "https://api.sarvam.ai/v1",
            "sarvam-105b-conversations",
            "https://dashboard.sarvam.ai",
        ),
        ProviderPreset("demo", "Scripted demo (no key, offline)", "", "", "", needs_key=False),
    ]
}

_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,100}$")
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{4}|sk_|gsk_|AIza)[A-Za-z0-9_\-*]{6,}")


def valid_model(model: str) -> bool:
    return bool(_MODEL_RE.match(model))


def scrub_secrets(text: str) -> str:
    """Mask anything that looks like an API key before it reaches logs."""
    return _SECRET_RE.sub(lambda m: m.group(1)[:4] + "***", text)
