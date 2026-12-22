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
from .repository import JsonRepository, Repository
from .state import InvalidStateToken, sign_state, verify_state
from .turn import TurnRequest, new_state, run_turn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def get_llm(settings: Settings = Depends(get_settings)) -> LLMProvider:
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
    )


def get_repo(settings: Settings = Depends(get_settings)) -> Repository:
    return _build_repo(settings.data_dir)


@lru_cache
def _build_repo(data_dir: Path) -> Repository:
    return JsonRepository(data_dir)


def get_agents(settings: Settings = Depends(get_settings)) -> dict[str, AgentConfig]:
    return load_agents(settings.agents_dir)


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


def create_app() -> FastAPI:
    app = FastAPI(title="Voice Agent POC", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    def config(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
        return {"access_code_required": bool(settings.demo_access_code), "llm_provider": settings.llm_provider}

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
    ) -> StreamingResponse:
        if settings.demo_access_code and not hmac.compare_digest(x_demo_code or "", settings.demo_access_code):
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

    public_dir = ROOT_DIR / "public"
    if public_dir.is_dir():  # local dev + containers; on Vercel the CDN serves public/ directly

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(public_dir / "index.html")

        app.mount("/", StaticFiles(directory=public_dir), name="static")

    return app
