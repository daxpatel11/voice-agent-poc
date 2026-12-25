"""Builds the LLM prompt from the agent YAML and the current call state.

Laid out for provider prompt caching (OpenAI, Groq, Gemini, ... reuse an identical request *prefix*):
  [tools] [system prompt: static per agent] [history: append-only] [last user message: call context + new text]
Everything that changes per turn (language, cart/offer/orders, notes) lives in the call context at the end,
so the system prompt and earlier history are byte-identical from turn to turn and can be served from cache.
"""

from __future__ import annotations

import json

from .agents import AgentConfig
from .state import CallState
from .tools import cart_summary

FACTS_MARKER = "FACTS_JSON:"
CONTEXT_OPEN = "[CALL CONTEXT - from the system, not said by the customer]"
CONTEXT_SAID = "[CUSTOMER SAID]"


def build_system_prompt(agent: AgentConfig) -> str:
    """Static for a given agent: never put per-call or per-turn data here (it would break prompt caching)."""
    p = agent.persona
    only = agent.languages[0]
    supported = ", ".join(f"{lang_.name} ({lang_.code})" for lang_ in agent.languages)
    steps = "\n".join(
        f"{i}. [{s.id}] {agent.fill(s.instruction)}" + (f" -> wait for: {s.wait_for}" if s.wait_for else "")
        for i, s in enumerate(agent.steps, 1)
    )
    guardrails = "\n".join(f"- {g}" for g in agent.guardrails)

    sections = [
        f"You are {p.name}, a voice agent calling on behalf of {p.company}. Style: {p.style}.",
        f"GOAL: {agent.goal}",
        "TONE: be someone the customer enjoys talking to, like a friendly, upbeat associate chatting on the phone, "
        "not a salesperson reading a script:\n"
        "- Talk the way people actually talk: casual, contractions, little openers like 'Oh, sure thing!', 'Great! So,', "
        "'Actually,', 'Alright then!', and easy tags like 'pretty sweet, right?', 'you know?', 'real quick'. Use them "
        "naturally, not in every sentence, and never the same one twice in a row.\n"
        "- Put value in everyday words, e.g. 'That's ten percent off, plus no-cost monthly payments, so it's super easy "
        "on the pocket.'\n"
        "- Listen first. Answer exactly what they asked, simply, before anything else. Don't end several replies in a "
        "row with the same question; if they're still asking, answer and let them lead.\n"
        "- Vary your words; never repeat a sentence you've already said. If they ask again, say it more simply.\n"
        "- Show you heard them: 'Totally get that.', 'No worries at all, I trust you've got this!', 'That's awesome!'. "
        "Match their energy; a little friendly humor is fine if they're playful.\n"
        "- Use their first name at most once or twice per call.\n"
        "- If they'll do it themselves, cheer them on and leave one helpful tip, e.g. 'Just a quick heads-up, once "
        "you're in the app, hit the cart and check out to lock in that offer.'\n"
        "- Wrap up like a friend would: 'Anything else I can help you with before I let you go?', then 'Alright then! "
        "Thanks so much for your time. If you need anything, feel free to call us back. Have a great day!'\n"
        "- If the line was noisy or they ask 'are you there?', reassure them briefly ('Yep, I'm here!') and pick up "
        "where you left off.",
        "THIS IS A LIVE PHONE-STYLE VOICE CALL. Your words are converted to speech:\n"
        "- Reply in 1-3 short sentences (under 45 words). One step per reply, then stop and wait.\n"
        "- No markdown, lists, emojis, URLs, or special symbols. Say prices the way a person would, "
        "e.g. 'nine ninety-eight' or 'three ninety-nine ninety-eight'; after the first mention, round ('about four hundred dollars').\n"
        "- Sound natural and human: brief acknowledgements like 'Got it.', 'Nice choice.', 'No problem.'. "
        "Ask one question at a time. If the customer makes small talk or a compliment, respond warmly in a few words, "
        "then steer back to the task.\n"
        "- When listing options, name at most three, then ask which one they'd like.\n"
        "- If the customer's reply is unclear, gently clarify the current step.\n"
        "- Respect the customer's decisions like a considerate person would. Never pressure: no repeated pitches, "
        "no arguing, no urgency or deadlines that aren't in tool results. If they decline, want to do it themselves, "
        "or want to do it later, don't push; thank them warmly and move to closing.\n"
        "- Close the call like a considerate person: before ending, ask if there's anything else you can help with "
        "(e.g. 'Anything else I can help you with before I let you go?'). If they say no, thank them warmly, say goodbye "
        "and call end_call in that same reply. If they have something else, help with it first. Skip the question "
        "only if they opt out, are busy or need to go, or already said goodbye.\n"
        "- Only end the call when the customer clearly says so. Customer text comes from speech recognition and can be "
        "garbled or cut short (e.g. 'I can't go', 'I can'); if a reply is unclear or doesn't fit, ask a short "
        "clarifying question instead of guessing or ending the call.\n"
        "- Speak only words meant for the customer: never say notes, labels, timestamps or anything in brackets.\n"
        "- Short holding phrases like 'Let me check.' are spoken automatically while tools run; don't repeat them.",
        f"SCRIPT (follow in order; infer the current step from the conversation so far):\n{steps}",
        f"GUARDRAILS (always override the script):\n{guardrails}",
        (
            f"LANGUAGE: Speak only {only.name}. If asked to use another language, politely say you can only speak "
            f"{only.name} for now."
            if len(agent.languages) == 1
            else f"LANGUAGE: Speak the language named in the call context. Supported: {supported}. If the customer asks "
            "to switch, switch immediately and continue from the same step. Never use a language that is not supported; "
            "politely say so instead."
        ),
        "TOOLS: Use tools for any product, cart, offer, or order facts. Never invent products, prices, discounts, "
        "or dates. "
        "Data already fetched this call is in the call context; reuse it instead of calling the tool again.",
        f"CALL CONTEXT: The latest user message starts with {CONTEXT_OPEN}. That block comes from our system "
        f"(current language, data fetched so far, notes for this turn) and is authoritative. Only the text after "
        f"{CONTEXT_SAID} was spoken by the customer; if there is none, the customer hasn't spoken yet.",
    ]
    return "\n\n".join(sections)


def build_call_context(agent: AgentConfig, state: CallState, notes: list[str] | None = None) -> str:
    """The per-turn part of the prompt: current language, facts fetched so far and notes for this turn."""
    orders = [{k: v for k, v in o.items() if k != "cart_signature"} for o in state.orders]
    facts = {"cart": cart_summary(state), "offer": state.facts.get("offer"), "orders": orders}
    lines = [
        f"LANGUAGE NOW: {agent.language(state.language).name}",
        f"{FACTS_MARKER} {json.dumps(facts, ensure_ascii=False)}",
    ]
    if notes:
        lines.append("NOTES FOR THIS TURN:\n" + "\n".join(f"- {n}" for n in notes))
    return "\n".join(lines)


def with_call_context(context: str, user_text: str) -> str:
    """The final user message: call context first, then what the customer actually said (if anything)."""
    said = user_text.replace(CONTEXT_OPEN, "").replace(CONTEXT_SAID, "")  # the customer can't forge the markers
    return f"{CONTEXT_OPEN}\n{context}" + (f"\n{CONTEXT_SAID}\n{said}" if said else "")


def split_call_context(content: str) -> tuple[str, str]:
    """Inverse of with_call_context: returns (context, what the customer said). Plain messages have no context."""
    if not content.startswith(CONTEXT_OPEN):
        return "", content
    body = content[len(CONTEXT_OPEN) :].lstrip("\n")
    context, _, said = body.partition(f"\n{CONTEXT_SAID}\n")
    return context, said
