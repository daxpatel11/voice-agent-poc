"""Agent definitions loaded from voice_agent/agents/*.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .tools import tools_for


class Persona(BaseModel):
    """Who the agent is: name, company and speaking style."""
    name: str
    company: str
    app_name: str = "app"
    style: str = "warm and concise"


class Language(BaseModel):
    """A language the agent may speak: code (e.g. en-IN), display name and speech locale."""
    code: str
    name: str
    speech_locale: str


class Step(BaseModel):
    """One step of the agent's goal-driven script, what the agent should do and, optionally, what reply to wait for."""
    id: str
    instruction: str
    wait_for: str | None = None


class SampleLine(BaseModel):
    """An example line of dialogue shown to the LLM as a style guide."""
    role: str
    text: str


class AgentConfig(BaseModel):
    """A whole agent as loaded from voice_agent/agents/<id>.yaml: persona, goal, steps, tools, guardrails, languages."""
    id: str
    name: str
    icon: str = "agent"
    description: str = ""
    category: str = ""
    persona: Persona
    customer_id: str
    goal: str
    languages: list[Language]
    default_language: str = "en"
    tools: list[str] = Field(default_factory=list)
    steps: list[Step]
    guardrails: list[str] = Field(default_factory=list)
    sample_transcript: list[SampleLine] = Field(default_factory=list)

    def language(self, code: str) -> Language:
        return next((lang for lang in self.languages if lang.code == code), self.languages[0])

    def fill(self, text: str) -> str:
        p = self.persona
        return text.format(persona=p.name, company=p.company, app_name=p.app_name)

    def public_view(self) -> dict:
        """What the browser needs; no prompts or guardrail internals."""
        return {
            "id": self.id,
            "name": self.name,
            "icon": self.icon,
            "description": self.description,
            "category": self.category,
            "persona": {"name": self.persona.name, "company": self.persona.company},
            "languages": [lang.model_dump() for lang in self.languages],
            "default_language": self.default_language,
            "sample_transcript": [line.model_dump() for line in self.sample_transcript],
        }


@lru_cache
def load_agents(agents_dir: Path) -> dict[str, AgentConfig]:
    agents: dict[str, AgentConfig] = {}
    for path in sorted(Path(agents_dir).glob("*.y*ml")):
        cfg = AgentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        if cfg.id in agents:
            raise ValueError(f"Duplicate agent id {cfg.id!r} in {path.name}")
        tools_for(cfg.tools)  # fail fast on unknown tool names
        agents[cfg.id] = cfg
    return agents
