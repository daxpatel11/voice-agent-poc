"""Runtime configuration, read from environment variables (and a local .env file if present)."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
log = logging.getLogger("voice_agent")


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader for local dev. Real env vars always win."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    """Server configuration from env vars / .env: default LLM provider/base URL/key/model/auth header,
    state-signing secret, optional demo access code, data and agents folders."""
    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_auth_header: str
    llm_auth_scheme: str
    llm_timeout_seconds: float
    state_secret: str
    demo_access_code: str
    data_dir: Path
    agents_dir: Path
    # Telephony (Twilio Media Streams + Deepgram). All optional; the phone line is off until they're set.
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""
    public_base_url: str = ""  # e.g. https://abc.ngrok-free.app: what Twilio uses to reach this server
    phone_allowed_numbers: tuple[str, ...] = ()  # outbound "call me" only dials these (E.164)
    phone_agent_id: str = "cart-recovery"
    deepgram_api_key: str = ""
    phone_tts_voice: str = "aura-2-thalia-en"


@lru_cache
def get_settings() -> Settings:
    _load_dotenv(ROOT_DIR / ".env")
    env = os.environ.get
    state_secret = env("STATE_SECRET", "")
    if not state_secret:
        # Fine for a single local process; serverless needs a shared secret across instances.
        log.warning("STATE_SECRET not set; using an ephemeral key (set it in production).")
        state_secret = secrets.token_urlsafe(32)
    return Settings(
        llm_provider=env("LLM_PROVIDER", "openai").lower(),
        llm_base_url=env("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        llm_api_key=env("LLM_API_KEY", ""),
        llm_model=env("LLM_MODEL", "gpt-4o-mini"),
        llm_auth_header=env("LLM_AUTH_HEADER", "Authorization"),
        llm_auth_scheme=env("LLM_AUTH_SCHEME", "Bearer"),
        llm_timeout_seconds=float(env("LLM_TIMEOUT_SECONDS", "30")),
        state_secret=state_secret,
        demo_access_code=env("DEMO_ACCESS_CODE", ""),
        data_dir=Path(env("DATA_DIR", str(ROOT_DIR / "data"))),
        agents_dir=Path(env("AGENTS_DIR", str(ROOT_DIR / "voice_agent" / "agents"))),
        twilio_account_sid=env("TWILIO_ACCOUNT_SID", ""),
        twilio_auth_token=env("TWILIO_AUTH_TOKEN", ""),
        twilio_phone_number=env("TWILIO_PHONE_NUMBER", ""),
        # Render sets RENDER_EXTERNAL_URL (https://<service>.onrender.com) automatically.
        public_base_url=(env("PUBLIC_BASE_URL") or env("RENDER_EXTERNAL_URL", "")).rstrip("/"),
        phone_allowed_numbers=tuple(n.strip() for n in env("PHONE_ALLOWED_NUMBERS", "").split(",") if n.strip()),
        phone_agent_id=env("PHONE_AGENT_ID", "cart-recovery"),
        deepgram_api_key=env("DEEPGRAM_API_KEY", ""),
        phone_tts_voice=env("PHONE_TTS_VOICE", "aura-2-thalia-en"),
    )
