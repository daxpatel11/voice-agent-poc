"""Builds the system prompt from the agent YAML and the current call state."""

from __future__ import annotations

import json

from .agents import AgentConfig
from .state import CallState
from .tools import cart_summary

FACTS_MARKER = "FACTS_JSON:"


def build_system_prompt(agent: AgentConfig, state: CallState, notes: list[str] | None = None) -> str:
    p = agent.persona
    lang = agent.language(state.language)
    supported = ", ".join(f"{lang_.name} ({lang_.code})" for lang_ in agent.languages)
    steps = "\n".join(
        f"{i}. [{s.id}] {agent.fill(s.instruction)}" + (f" -> wait for: {s.wait_for}" if s.wait_for else "")
        for i, s in enumerate(agent.steps, 1)
    )
    guardrails = "\n".join(f"- {g}" for g in agent.guardrails)
    orders = [{k: v for k, v in o.items() if k != "cart_signature"} for o in state.orders]
    facts = {"cart": cart_summary(state), "offer": state.facts.get("offer"), "orders": orders}

    sections = [
        f"You are {p.name}, a voice agent calling on behalf of {p.company}. Style: {p.style}.",
        f"GOAL: {agent.goal}",
        "THIS IS A LIVE PHONE-STYLE VOICE CALL. Your words are converted to speech:\n"
        "- Reply in 1-3 short sentences (under 45 words). One step per reply, then stop and wait.\n"
        "- No markdown, lists, emojis, URLs, or special symbols. Say prices the way a person would, "
        "e.g. 'nine ninety-eight' or 'three hundred ninety-nine dollars'.\n"
        "- Sound natural and human: brief acknowledgements like 'Got it.', 'Nice choice.', 'No problem.'. "
        "Ask one question at a time. If the customer makes small talk or a compliment, respond warmly in a few words, "
        "then steer back to the task.\n"
        "- When listing options, name at most three, then ask which one they'd like.\n"
        "- If the customer's reply is unclear or not a confirmation, gently repeat or clarify the current step.\n"
        "- A previous reply of yours ending in '[interrupted by user at mm:ss]' was cut off there: the customer only heard "
        "the words before it. Respond to what they said; don't repeat the whole reply, and never say the marker.\n"
        "- Short holding phrases like 'Let me check.' are spoken automatically while tools run; don't repeat them.",
        f"SCRIPT (follow in order; infer the current step from the conversation so far):\n{steps}",
        f"GUARDRAILS (always override the script):\n{guardrails}",
        (
            f"LANGUAGE: Speak only {lang.name}. If asked to use another language, politely say you can only speak "
            f"{lang.name} for now."
            if len(agent.languages) == 1
            else f"LANGUAGE: Currently speaking {lang.name}. Supported: {supported}. If the customer asks to switch, "
            "switch immediately and continue from the same step. Never use a language that is not supported; "
            "politely say so instead."
        ),
        "TOOLS: Use tools for any product, cart, offer, or order facts. Never invent products, prices, discounts, "
        "or dates. "
        "Data already fetched this call is below; reuse it instead of calling the tool again.\n"
        f"{FACTS_MARKER} {json.dumps(facts, ensure_ascii=False)}",
    ]
    if notes:
        sections.append("NOTES FOR THIS TURN:\n" + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(sections)
