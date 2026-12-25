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
    )
