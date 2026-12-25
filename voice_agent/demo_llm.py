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

CART_LINES = [
    "Hi! I'm Natalie from Sam's Club. Do you have a couple of minutes to chat?",
    "Great! So, I noticed you left a {item} in your cart. There's a limited-time deal on it right now. Would you like to hear about it?",
    "Awesome! You'll get ${savings} in instant savings plus free shipping, and monthly payments are available. Should we go ahead and complete your order?",
    "Perfect! First, could you please open the Sam's Club app for me?",
    "Great! Now tap the cart icon. Let me know once you're there.",
    "Awesome. Now tap Check out. Got it?",
    "Almost there! Would you like to pay in full or use monthly payments? You'll enter payment details only in the app.",
    "Got it! Go ahead and finish the payment in the app. Let me know once it's done.",
    "Perfect! You're all set. Your {item} will arrive {eta}. Is there anything else I can help you with?",
    "Thanks so much for your time! Have a wonderful day!",
]
CART_STEP_TOOLS = {1: "get_cart", 2: "get_offer", 8: "place_order"}

_NEGATIVE = re.compile(r"\b(no|not now|busy|later)\b", re.I)
_OFF_TOPIC = re.compile(r"\b(weather|football|joke|movie|news|politics)\b", re.I)
_HUMAN = re.compile(r"\b(human|person|representative|real agent)\b", re.I)
_COMPLIMENT = re.compile(r"\b(beautiful|amazing|lovely|love your voice|sound great|awesome voice|cute)\b", re.I)
_DONE = re.compile(r"\b(that'?s it|that'?s all|nothing( else)?|i'?m good|no thanks|nope|all set|done)\b|^\s*no\b", re.I)
_CHANGE = re.compile(r"\b(actually|instead|change|make it|switch|remove|cancel|scratch that)\b", re.I)
_REMOVE = re.compile(r"\b(remove|cancel|scratch that|take off|delete)\b", re.I)
_SUGGEST = re.compile(r"\b(recommend|suggest|goes well|go with|what else|sides?|something|surprise me)\b", re.I)
_NAME = re.compile(r"\b(?:i'?m|i am|my name is|this is|it'?s|call me|name'?s)\s+([a-z][a-z'-]+)", re.I)
_NOT_NAMES = {"good", "fine", "great", "okay", "ok", "looking", "here", "just", "not", "doing", "well", "ready"}


class ScriptedDemoLLM:
    """Offline stand-in for a real LLM: walks the agent scripts with keyword rules and calls tools,
    so demos and e2e tests work with no API key or network."""
    provider_id = "demo"
    model = "scripted"

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        system = messages[0]["content"]
        script = _order_script if "[ask_order]" in system else _cart_script
        context, messages = _strip_call_context(messages)
        for ev in script(messages, _facts(context)):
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
        if 1 <= step < 8 and _is_negative(last_user):
            line = "No problem! I'll call you another time." if step == 1 else "No problem at all! I'll send you a reminder later."
            return _say(line + " Have a great day!", _end("not_now"))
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
    return _say(text, _end("completed")) if step == len(CART_LINES) - 1 else _say(text)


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


# ---------------------------------------------------------------- Order Assistant (phase from last question)

Q_NAME = "What's your name?"
Q_ORDER = "Are you looking to order something today?"
Q_START = "What can I get started for you?"
Q_WHICH = "Which one would you like?"
Q_ELSE = "Anything else with that?"
Q_ELSE2 = "Anything else for you?"
Q_ADDON = "Want to add one?"
Q_FULFIL = "Would you like pickup at the club or delivery?"
Q_HELP = "Is there anything else I can help with?"


def _order_script(messages: list[dict[str, Any]], facts: dict[str, Any]) -> list[LLMEvent]:
    users = [m["content"] for m in messages if m["role"] == "user"]
    last_user = (users[-1] if users else "").strip()
    low = last_user.lower()
    asked = next((m["content"] for m in reversed(messages) if _said(m)), "")
    name = _customer_name(users)
    cart = (facts.get("cart") or {}).get("items") or []

    tool = _last_tool(messages)
    if tool:
        return _after_tool(*tool, low=low, customer=name)
    if not asked:
        return _say(f"Hey, I'm Natalie from Sam's Club. {Q_NAME}")
    guard = _common_guards(last_user, _last_question(asked))
    if guard:
        return guard
    thanks = f"Haha, thanks {name}, I appreciate that. " if _COMPLIMENT.search(low) else ""

    if asked.endswith(Q_NAME):
        return _say(f"Hi {name}! {Q_ORDER}" if name != "there" else f"Nice to meet you! {Q_ORDER}")
    if asked.endswith(Q_HELP):
        return _say(f"Thanks {name}, enjoy! Have a great day!", _end("completed"))
    if asked.endswith(Q_FULFIL):
        if "pick" in low or "deliver" in low:
            return _tool("place_order", {"fulfillment": "pickup" if "pick" in low else "delivery"})
        return _say(f"{thanks}{Q_FULFIL}")
    if cart and _CHANGE.search(low):
        if _REMOVE.search(low):
            return _tool("modify_cart", {"action": "remove", "sku": cart[-1]["sku"]})
        variant = _variant_word(low)
        if variant:
            return _tool("modify_cart", {"action": "update", "sku": cart[-1]["sku"], "variant": variant})
    m = re.search(r"Nice choice, an? (.+?)\. Would you like", asked)
    if m:  # answering a variant question: look the product up again (no memory between turns)
        return _tool("search_products", {"query": f"{m.group(1)} {low}"})
    if asked.endswith((Q_ELSE, Q_ELSE2, Q_ADDON)) and cart:
        if _DONE.search(low):
            return _say(f"{thanks}Sounds good. {Q_FULFIL}".strip())
        if _SUGGEST.search(low):
            return _tool("get_recommendations", {"sku": cart[-1]["sku"]})
    if asked.endswith(Q_ORDER) and not _has_product_words(low):
        return _say(f"{thanks}{Q_START}" if thanks else f"Great! {Q_START}")
    if thanks and not _has_product_words(low):
        return _say(f"{thanks}{_last_question(asked)}")
    return _tool("search_products", {"query": last_user[:80]})


def _after_tool(tool: str, args: dict[str, Any], result: dict[str, Any], *, low: str, customer: str) -> list[LLMEvent]:
    if tool in ("end_call", "handoff_to_human"):
        return []
    if tool == "search_products":
        low = str(args.get("query") or low).lower()
        results = result.get("results") or []
        if not results:
            return _say("Hmm, I couldn't find that one. We have café pizza, hot dogs, rotisserie chicken, and more. What would you like?")
        product = _pick(results, low)
        if not product:
            names = [r["name"] for r in results[:3]]
            listed = ", ".join(f"a {n}" for n in names[:-1]) + f", and a {names[-1]}" if len(names) > 2 else " and ".join(f"a {n}" for n in names)
            return _say(f"Got it. We have {listed}. {Q_WHICH}")
        variant = _match_variant(product["variants"], low)
        if variant:
            return _tool("add_item_to_cart", {"sku": product["sku"], "variant": variant["id"], "quantity": _qty(low)})
        labels = [v["label"] for v in product["variants"]]
        return _say(f"Nice choice, a {product['name']}. Would you like {' or '.join(_article(x) for x in labels)}?")
    if tool == "add_item_to_cart":
        if not result.get("ok"):
            return _say("Sorry, which option would you like? " + ", ".join(result.get("options") or []) + ".")
        line = result["added"]
        return _say(f"Alright, adding {_phrase(line)}. {Q_ELSE}")
    if tool == "modify_cart":
        if not result.get("ok"):
            return _say(f"Hmm, I couldn't change that. {Q_ELSE2}")
        if "removed" in result:
            return _say(f"No problem, I've removed the {result['removed']['short_name']}. {Q_ELSE2}")
        return _say(f"No problem, I've updated that to {_phrase(result['updated'])}. {Q_ELSE2}")
    if tool == "get_recommendations":
        recs = result.get("results") or []
        if not recs:
            return _say(f"Sounds good. {Q_FULFIL}")
        listed = " or a ".join(r["name"] for r in recs[:2])
        return _say(f"Sure! Members love it with a {listed}. {Q_ADDON}")
    if tool == "place_order":
        if not result.get("ok"):
            return _say(f"Sorry, something went wrong placing that. {Q_FULFIL}")
        count = sum(int(x.split(" x ", 1)[0]) for x in result["items"])
        items = "one item" if count == 1 else f"{count} items"
        return _say(
            f"You're all set, {customer}! That's {items} for ${result['total']:.2f}, {result['delivery_estimate']}. "
            f"You'll pay in the app. {Q_HELP}"
        )
    return _say(Q_ELSE2)


def _customer_name(users: list[str]) -> str:
    for u in users[:3]:
        m = _NAME.search(u)
        if m and m.group(1).lower() not in _NOT_NAMES:
            return m.group(1).capitalize()
    if users and re.fullmatch(r"[A-Za-z'-]{2,20}[.!]?", users[0].strip()):
        return users[0].strip().rstrip(".!").capitalize()
    return "there"


def _said(m: dict[str, Any]) -> bool:
    """A completed assistant reply from an earlier turn (not this turn's hold phrase before a tool call)."""
    return m["role"] == "assistant" and bool(m.get("content")) and not m.get("tool_calls")


def _last_question(text: str) -> str:
    parts = re.findall(r"[^.!?]*\?", text)
    return parts[-1].strip() if parts else ""


_GENERIC = {"pizza", "drink", "water", "coffee", "chicken", "towels", "paper", "the", "a", "one"}


def _has_product_words(low: str) -> bool:
    return bool(re.search(r"\b(pizza|hot ?dog|drink|soda|water|coffee|chicken|churro|salad|rolls|towels|food|lunch|dinner)\b", low))


def _pick(results: list[dict[str, Any]], low: str) -> dict[str, Any] | None:
    if len(results) == 1:
        return results[0]
    hits = [r for r in results if any(w in low for w in r["name"].lower().split() if w not in _GENERIC)]
    return hits[0] if len(hits) == 1 else None


def _match_variant(variants: list[dict[str, Any]], low: str) -> dict[str, Any] | None:
    if len(variants) == 1:
        return variants[0]
    for v in variants:
        keys = {v["id"].lower(), v["label"].split()[0].lower(), v["label"].split("-")[0].lower()}
        if any(re.search(rf"\b{re.escape(k)}\b", low) for k in keys if k):
            return v
    return None


def _variant_word(low: str) -> str | None:
    for w in ("whole", "slice", "large", "regular", "40", "24", "3", "2", "15", "12"):
        if re.search(rf"\b{w}\b", low):
            return w
    return None


def _qty(low: str) -> int:
    m = re.search(r"\b(two|three|four|2|3|4)\b(?![- ]?(?:pound|pack|roll|lb|count|inch))", low)
    if not m:
        return 1
    return {"two": 2, "three": 3, "four": 4}.get(m.group(1)) or int(m.group(1))


def _article(label: str) -> str:
    return f"a {label}"


def _phrase(line: dict[str, Any]) -> str:
    name, label = line["short_name"], line["name"].split("(", 1)[-1].rstrip(")") if "(" in line["name"] else ""
    qty = line["quantity"]
    if qty > 1:
        return f"{qty} of the {label + ' ' if label and label != 'whole chicken' else ''}{name}"
    lead = "a"
    if not label or label.startswith("whole chicken") or label == "regular" and line["sku"] in ("SC-CAFE-HOTDOG", "SC-CAFE-CHURRO", "MM-CAESAR-SALAD"):
        return f"{lead} {name}"
    if label.startswith("whole"):
        return f"{lead} whole {name}"
    if label in ("regular", "large") or label.endswith("count"):
        return f"{lead} {label} {name}"
    return f"{lead} {label} of {name}"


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
