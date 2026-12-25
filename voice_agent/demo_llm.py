"""Deterministic offline 'LLM' that walks the Sam's Club agent scripts.

Used when LLM_PROVIDER=fake or the "Scripted demo" provider: Playwright e2e tests, offline demos, and UI
work without an API key. It is intentionally simple keyword logic, not a model.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator

from .llm import LLMEvent, TextDelta, ToolCall
from .prompt import FACTS_MARKER, split_call_context

DEFLECT = "I can only help with your order today."
ANYTHING_ELSE = "Anything else I can help you with before I let you go?"
WHAT_ELSE = "Sure thing! What else can I help you with?"

CART_LINES = [
    "Hi! I'm Natalie from Sam's Club. Do you have a couple of minutes to chat?",
    "Great! So, I noticed you left a {item} in your cart without checking out. Actually, there's a limited-time deal on it right now. Would you like to hear more about it?",
    "Oh, it's a good one! You'll get ${savings} in instant savings plus free shipping, and you can split it into monthly payments, so it's super easy on the pocket. Pretty sweet, right? Want me to help you grab it?",
    "Awesome! First, could you open the Sam's Club app for me real quick?",
    "Great! Now tap the cart icon, and let me know once you're there.",
    "Perfect. Now tap Check out. Got it?",
    "Almost there! Would you like to pay in full or use monthly payments? You'll enter payment details only in the app.",
    "Got it! Go ahead and finish the payment in the app, and let me know once it's done.",
    "That's awesome, you're all set! Your {item} will arrive {eta}. " + ANYTHING_ELSE,
]
GOODBYE = "Alright then! Thanks so much for your time. If you need anything, feel free to call us back. Have a great day!"
CART_STEP_TOOLS = {1: "get_cart", 2: "get_offer", 8: "place_order"}

_NEGATIVE = re.compile(r"\b(no|not now|busy|later)\b", re.I)
_SELF_SERVE = re.compile(r"\b(myself|on my own|i(?:'ll| will) (?:do|order|buy|finish|handle) it|i know how|offline|in the club)\b", re.I)
_OFF_TOPIC = re.compile(r"\b(weather|football|joke|movie|news|politics)\b", re.I)
_NOTHING_ELSE = re.compile(r"\b(no|nope|nah|nothing|that'?s (?:all|it)|that is all|i'?m good|all good|all set|bye|goodbye)\b", re.I)
_BUSY = re.compile(r"\b(busy|in a meeting|driving|(?:got|have|need) to go|gotta go)\b", re.I)
_HUMAN = re.compile(r"\b(human|person|representative|real agent)\b", re.I)


class ScriptedDemoLLM:
    """Offline stand-in for a real LLM: walks the agent scripts with keyword rules and calls tools,
    so demos and e2e tests work with no API key or network."""
    provider_id = "demo"
    model = "scripted"

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        context, messages = _strip_call_context(messages)
        for ev in _cart_script(messages, _facts(context)):
            yield ev


def _words(text: str) -> list[TextDelta]:
    return [TextDelta(w + " ") for w in text.split(" ")]


def _say(text: str, *tool: ToolCall) -> list[LLMEvent]:
    return [*_words(text), *tool]


def _tool(name: str, args: dict[str, Any] | None = None) -> list[LLMEvent]:
    return [ToolCall(f"call_{name}", name, json.dumps(args or {}))]


def _end(reason: str) -> ToolCall:
    return ToolCall("call_end", "end_call", json.dumps({"reason": reason}))


def _last_tool(messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    if messages[-1]["role"] != "tool":
        return None
    fn = messages[-2]["tool_calls"][0]["function"]
    return fn["name"], json.loads(fn.get("arguments") or "{}"), json.loads(messages[-1]["content"])


def _common_guards(last_user: str, current_question: str) -> list[LLMEvent] | None:
    if last_user and _HUMAN.search(last_user):
        return _say("Sure, I'll have a colleague call you back shortly.", ToolCall("call_handoff", "handoff_to_human", "{}"))
    if last_user and _OFF_TOPIC.search(last_user):
        return _say(f"{DEFLECT} {current_question}".strip())
    return None


# ---------------------------------------------------------------- Cart Recovery (step-count script)


def _cart_script(messages: list[dict[str, Any]], facts: dict[str, Any]) -> list[LLMEvent]:
    users = [m["content"] for m in messages if m["role"] == "user"]
    last_user = users[-1] if users else ""
    step = sum(1 for m in messages if _said(m) and not m["content"].startswith(DEFLECT))
    tool = _last_tool(messages)
    if tool:
        name, _args, result = tool
        if step == 0 or name in ("end_call", "handoff_to_human"):
            return []
        facts[{"get_cart": "cart", "get_offer": "offer", "place_order": "order"}.get(name, name)] = result
    else:
        last_agent = next((m["content"] for m in reversed(messages) if _said(m)), "")
        if ANYTHING_ELSE in last_agent or WHAT_ELSE in last_agent:  # wrapping up: close once they need nothing else
            if _NOTHING_ELSE.search(last_user or ""):
                return _say(GOODBYE, _end(_end_reason(facts, users)))
            return _say(WHAT_ELSE)
        if 1 <= step < 8 and _SELF_SERVE.search(last_user or ""):
            return _say(
                "No worries at all, I trust you've got this! Just a quick heads-up, once you're in the app, hit the cart "
                f"and check out to lock in that offer. {ANYTHING_ELSE}"
            )
        if 1 <= step < 8 and _is_negative(last_user):
            if step == 1 or _BUSY.search(last_user):  # busy people get a quick goodbye, no extra question
                return _say("No problem! I'll call you another time. Have a great day!", _end("not_now"))
            return _say(f"Totally get that! The deal's waiting in your cart whenever you're ready. {ANYTHING_ELSE}")
        guard = _common_guards(last_user, CART_LINES[max(step - 1, 0)].split(". ")[-1])
        if guard:
            return guard
        name = CART_STEP_TOOLS.get(step)
        if name and not (name == "get_offer" and facts.get("offer")):
            args = {"payment_mode": "monthly" if any("month" in u.lower() for u in users) else "pay_in_full", "fulfillment": "delivery"} if name == "place_order" else {}
            return _tool(name, args)
    if step >= len(CART_LINES):
        return []
    offer = facts.get("offer") or {}
    text = CART_LINES[step].format(item=_cart_item(facts), savings=_num(offer.get("instant_savings", 0)), eta=_eta(facts))
    return _say(text)


def _end_reason(facts: dict[str, Any], users: list[str]) -> str:
    if facts.get("order") or facts.get("orders"):
        return "completed"
    return "self_serve" if any(_SELF_SERVE.search(u) for u in users) else "not_now"


def _is_negative(text: str) -> bool:
    return bool(text) and bool(_NEGATIVE.search(text)) and "month" not in text.lower()


def _cart_item(facts: dict[str, Any]) -> str:
    items = (facts.get("cart") or {}).get("items") or [{}]
    return items[0].get("short_name", "item")


def _eta(facts: dict[str, Any]) -> str:
    order = facts.get("order") or ((facts.get("orders") or [None])[-1] or {})
    return order.get("delivery_estimate", "soon")


def _num(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


def _said(m: dict[str, Any]) -> bool:
    """A completed assistant reply from an earlier turn (not this turn's hold phrase before a tool call)."""
    return m["role"] == "assistant" and bool(m.get("content")) and not m.get("tool_calls")


def _strip_call_context(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The scripts key off what the customer said: drop the call-context block (keeping it for facts)."""
    context, out = "", []
    for m in messages:
        if m["role"] == "user":
            ctx, said = split_call_context(m["content"])
            context = ctx or context
            if not said:
                continue  # opening turn: context only, the customer hasn't spoken
            m = {**m, "content": said}
        out.append(m)
    return context, out


def _facts(context: str) -> dict[str, Any]:
    idx = context.find(FACTS_MARKER)
    if idx < 0:
        return {}
    raw = context[idx + len(FACTS_MARKER) :].split("\n", 1)[0].strip()
    try:
        return {k: v for k, v in json.loads(raw).items() if v}
    except json.JSONDecodeError:
        return {}


class PacedDemoLLM(ScriptedDemoLLM):
    """The scripted demo at a realistic LLM pace (first-token delay + per-word streaming), so the
    pipeline view shows what streaming buys you. Tests use the instant ScriptedDemoLLM."""

    def __init__(self, first_token_s: float = 0.35, per_word_s: float = 0.03):
        self.first_token_s = first_token_s
        self.per_word_s = per_word_s

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        await asyncio.sleep(self.first_token_s)
        async for ev in super().stream(messages, tools):
            if isinstance(ev, TextDelta):
                for word in re.findall(r"\S+\s*", ev.text):
                    yield TextDelta(word)
                    await asyncio.sleep(self.per_word_s)
            else:
                yield ev
