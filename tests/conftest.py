from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from voice_agent.agents import load_agents
from voice_agent.config import ROOT_DIR, Settings, get_settings
from voice_agent.repository import JsonRepository

AGENT_ID = "cart-recovery"


def make_settings(**overrides: Any) -> Settings:
    base = dict(
        llm_provider="fake",
        llm_base_url="http://llm.invalid/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        llm_auth_header="Authorization",
        llm_auth_scheme="Bearer",
        llm_timeout_seconds=5.0,
        state_secret="test-secret",
        demo_access_code="",
        data_dir=ROOT_DIR / "data",
        agents_dir=ROOT_DIR / "voice_agent" / "agents",
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def agent():
    return load_agents(ROOT_DIR / "voice_agent" / "agents")[AGENT_ID]


@pytest.fixture
def repo():
    return JsonRepository(ROOT_DIR / "data")


@pytest.fixture
def app_factory():
    """Build an app with optional settings overrides and an optional injected LLM (never the real one)."""
    from voice_agent.app import create_app, get_llm

    def build(llm=None, **settings_overrides):
        app = create_app()
        settings = make_settings(**settings_overrides)
        app.dependency_overrides[get_settings] = lambda: settings
        if llm is not None:
            app.dependency_overrides[get_llm] = lambda: llm
        return TestClient(app)

    return build


def parse_sse(body: str) -> list[dict[str, Any]]:
    return [json.loads(chunk[len("data: "):]) for chunk in body.split("\n\n") if chunk.startswith("data: ")]


class Conversation:
    """Drives the HTTP API exactly like the browser: holds history + state token between turns."""

    def __init__(self, client: TestClient, agent_id: str = AGENT_ID, headers: dict[str, str] | None = None):
        self.client = client
        self.agent_id = agent_id
        self.headers = headers or {}
        self.history: list[dict[str, str]] = []
        self.token: str | None = None
        self.state: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []

    def say(self, user_text: str = "") -> str:
        resp = self.client.post(
            f"/api/agents/{self.agent_id}/turn",
            json={"history": self.history, "state": self.token, "user_text": user_text},
            headers=self.headers,
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/event-stream")
        self.events = parse_sse(resp.text)
        state_ev = next(e for e in self.events if e["type"] == "state")
        self.token, self.state = state_ev["token"], state_ev["state"]
        reply = next(e for e in self.events if e["type"] == "done")["reply"]
        redacted = next((e["text"] for e in self.events if e["type"] == "user_redacted"), None)
        if user_text:
            self.history.append({"role": "user", "content": redacted or user_text})
        self.history.append({"role": "assistant", "content": reply})
        return reply

    @property
    def tools(self) -> list[str]:
        return [e["name"] for e in self.events if e["type"] == "tool"]
