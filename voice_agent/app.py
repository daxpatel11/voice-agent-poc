"""FastAPI application factory. Stateless: safe for serverless (Vercel) and containers."""

from __future__ import annotations

import hmac
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agents import AgentConfig, load_agents
from .config import ROOT_DIR, Settings, get_settings
from .llm import LLMProvider, OpenAICompatibleProvider
from .providers import PRESETS, valid_model
from .repository import JsonRepository, Repository
from .state import InvalidStateToken, sign_state, verify_state
from .tts import VOICES, TTSError, TTSRequest, synthesize
from .turn import TurnRequest, new_state, run_turn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def _server_llm_available(settings: Settings) -> bool:
    return settings.llm_provider == "fake" or bool(settings.llm_api_key)


def _uses_own_llm(provider: str | None, key: str | None) -> bool:
    return provider == "demo" or bool(key)


def get_llm(
    settings: Settings = Depends(get_settings),
    x_llm_provider: str | None = Header(default=None),
    x_llm_key: str | None = Header(default=None),
    x_llm_model: str | None = Header(default=None),
) -> LLMProvider:
    """Per-request LLM: the user's own key/provider from the browser if sent, else the server's configuration."""
    if x_llm_provider == "demo":
        from .demo_llm import PacedDemoLLM

        return PacedDemoLLM()
    if x_llm_key:
        preset = PRESETS.get(x_llm_provider or "openai")
        if not preset or not preset.needs_key:
            raise HTTPException(400, f"Unknown LLM provider {x_llm_provider!r}")
        model = (x_llm_model or preset.default_model).strip()
        if not valid_model(model):
            raise HTTPException(400, "Invalid model name")
        return OpenAICompatibleProvider(
            base_url=preset.base_url,
            api_key=x_llm_key.strip(),
            model=model,
            timeout=settings.llm_timeout_seconds,
            provider_id=preset.id,
        )
    if not _server_llm_available(settings):
        raise HTTPException(400, "An API key is required. Open Settings to add your own.")
    return _build_llm(settings)


@lru_cache
def _build_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        from .demo_llm import ScriptedDemoLLM

        return ScriptedDemoLLM()
    return OpenAICompatibleProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        auth_header=settings.llm_auth_header,
        auth_scheme=settings.llm_auth_scheme,
        timeout=settings.llm_timeout_seconds,
        provider_id=settings.llm_provider,
    )


def _server_tts_key(settings: Settings) -> str:
    """The server's key can voice too, but only when the server itself is configured for OpenAI."""
    on_openai = settings.llm_provider == "openai" and settings.llm_base_url.startswith("https://api.openai.com")
    return settings.llm_api_key if on_openai else ""


def get_tts_transport():  # overridden in tests
    return None


def get_repo(settings: Settings = Depends(get_settings)) -> Repository:
    return _build_repo(settings.data_dir)


@lru_cache
def _build_repo(data_dir: Path) -> Repository:
    return JsonRepository(data_dir)


def get_agents(settings: Settings = Depends(get_settings)) -> dict[str, AgentConfig]:
    return load_agents(settings.agents_dir)


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


# Unversioned UI files: browsers must revalidate (cheap 304 via ETag) so a new deploy never mixes new HTML with stale CSS/JS.
REVALIDATE = {"Cache-Control": "no-cache"}


class RevalidatingStaticFiles(StaticFiles):
    """Serves public/ with Cache-Control: no-cache (the same policy vercel.json sets on the CDN)."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(REVALIDATE)
        return response


def create_app() -> FastAPI:
    app = FastAPI(title="Voice Agent POC", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    def config(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
        return {
            "access_code_required": bool(settings.demo_access_code),
            "server_llm_available": _server_llm_available(settings),
            "providers": [
                {"id": p.id, "label": p.label, "default_model": p.default_model, "key_url": p.key_url, "needs_key": p.needs_key}
                for p in PRESETS.values()
            ],
            "server_tts_available": bool(_server_tts_key(settings)),
            "tts_voices": list(VOICES),
        }

    @app.get("/api/agents")
    def list_agents(agents: dict[str, AgentConfig] = Depends(get_agents)) -> list[dict[str, Any]]:
        return [a.public_view() for a in agents.values()]

    @app.get("/api/agents/{agent_id}")
    def get_agent(agent_id: str, agents: dict[str, AgentConfig] = Depends(get_agents)) -> dict[str, Any]:
        if agent_id not in agents:
            raise HTTPException(404, "Unknown agent")
        return agents[agent_id].public_view()

    @app.post("/api/agents/{agent_id}/turn")
    async def turn(
        agent_id: str,
        req: TurnRequest,
        settings: Settings = Depends(get_settings),
        agents: dict[str, AgentConfig] = Depends(get_agents),
        llm: LLMProvider = Depends(get_llm),
        repo: Repository = Depends(get_repo),
        x_demo_code: str | None = Header(default=None),
        x_llm_provider: str | None = Header(default=None),
        x_llm_key: str | None = Header(default=None),
    ) -> StreamingResponse:
        # The access code protects the server's own key; users bringing their own key (or the offline demo) skip it.
        own = _uses_own_llm(x_llm_provider, x_llm_key)
        if settings.demo_access_code and not own and not hmac.compare_digest(x_demo_code or "", settings.demo_access_code):
            raise HTTPException(401, "Invalid or missing demo access code")
        agent = agents.get(agent_id)
        if not agent:
            raise HTTPException(404, "Unknown agent")
        if req.state:
            try:
                state = verify_state(req.state, settings.state_secret)
            except InvalidStateToken as exc:
                raise HTTPException(400, f"Invalid call state: {exc}") from exc
            if state.agent_id != agent.id:
                raise HTTPException(400, "Call state belongs to a different agent")
        else:
            state = new_state(agent)

        async def events() -> AsyncIterator[bytes]:
            async for ev in run_turn(agent, state, req.history, req.user_text, llm, repo):
                if ev["type"] == "end":
                    st = ev["state"]
                    public = st.model_dump(include={"call_id", "language", "turns", "ended", "end_reason", "opted_out", "handoff", "orders"})
                    yield _sse({"type": "state", "state": public, "token": sign_state(st, settings.state_secret)})
                    yield _sse({"type": "done", "reply": ev["reply"]})
                else:
                    yield _sse(ev)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/tts")
    async def tts(
        req: TTSRequest,
        settings: Settings = Depends(get_settings),
        transport=Depends(get_tts_transport),
        x_demo_code: str | None = Header(default=None),
        x_llm_provider: str | None = Header(default=None),
        x_llm_key: str | None = Header(default=None),
    ) -> StreamingResponse:
        if req.voice not in VOICES:
            raise HTTPException(400, "Unknown voice")
        if x_llm_key and (x_llm_provider or "openai") == "openai":
            key = x_llm_key.strip()
        else:
            key = _server_tts_key(settings)
            if not key:
                raise HTTPException(400, "The OpenAI voice needs an OpenAI API key. Add one in Settings.")
            if settings.demo_access_code and not hmac.compare_digest(x_demo_code or "", settings.demo_access_code):
                raise HTTPException(401, "Invalid or missing demo access code")
        try:
            audio = await synthesize(req.text, req.voice, key, transport)
        except TTSError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        return StreamingResponse(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    from .phone import router as phone_router

    app.include_router(phone_router)

    public_dir = ROOT_DIR / "public"
    if public_dir.is_dir():  # local dev + containers; on Vercel the CDN serves public/ directly

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(public_dir / "index.html", headers=REVALIDATE)

        app.mount("/", RevalidatingStaticFiles(directory=public_dir), name="static")

    return app
