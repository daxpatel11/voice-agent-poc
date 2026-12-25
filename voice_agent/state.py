"""Call state. The browser holds it between turns; the server signs it so it can't be tampered with."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field


class CallState(BaseModel):
    """Everything the call needs to remember between turns (language, working cart, fake orders,
    cached offer, opt-out / handoff / ended flags).
    Held by the browser as an HMAC-signed token; the server keeps nothing."""
    call_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    agent_id: str
    customer_id: str
    language: str = "en"
    turns: int = 0
    facts: dict[str, Any] = Field(default_factory=dict)  # cached tool results (offer)
    cart: list[dict[str, Any]] | None = None  # working cart, seeded from the repo on first use
    orders: list[dict[str, Any]] = Field(default_factory=list)  # fake write confirmations
    ended: bool = False
    end_reason: str | None = None
    opted_out: bool = False
    handoff: bool = False
    payment_data_blocked: int = 0
    started_at: float = Field(default_factory=time.time)


class InvalidStateToken(Exception):
    """Raised when the state token from the browser is missing a valid signature or has been tampered with."""
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def sign_state(state: CallState, secret: str) -> str:
    body = _b64(json.dumps(state.model_dump(), separators=(",", ":")).encode())
    sig = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_state(token: str, secret: str) -> CallState:
    try:
        body, sig = token.split(".", 1)
    except ValueError as exc:
        raise InvalidStateToken("malformed state token") from exc
    expected = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        raise InvalidStateToken("state signature mismatch")
    try:
        return CallState.model_validate_json(_unb64(body))
    except Exception as exc:  # noqa: BLE001
        raise InvalidStateToken("invalid state payload") from exc
