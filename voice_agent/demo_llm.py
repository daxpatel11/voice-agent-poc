"""Deterministic offline 'LLM' that walks the Cart Recovery script.

Used when LLM_PROVIDER=fake: Playwright e2e tests, offline demos, and UI work without an API key.
It is intentionally simple keyword logic, not a model.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator

from .llm import LLMEvent, TextDelta, ToolCall
from .prompt import FACTS_MARKER

DEFLECT = {"en": "I can only help with your cart today.", "hi": "मैं आज सिर्फ़ आपके कार्ट में मदद कर सकती हूँ।"}

LINES = {
    "en": [
        "Hi! I'm Simran from NovaMart. Do you have a couple of minutes to chat?",
        "Great! So, I noticed you left an {item} in your cart without checking out. There's a limited-time deal right now. Would you like to hear about it?",
        "Awesome! We've got a flat {pct} percent off plus No Cost EMI on that {item}. Should we go ahead and complete your order?",
        "Perfect! First, could you please open the NovaMart app for me?",
        "Great! Now tap on the cart section. Let me know once you're there.",
        "Awesome. Now tap on Proceed to buy. Got it?",
        "Almost there! Would you prefer a one-time payment or the No Cost EMI option? You'll enter payment details only in the app.",
        "Got it! Go ahead and finish the payment in the app. Let me know once it's done.",
        "Perfect! You're all set. You'll receive your {item} {eta}. Is there anything else I can help you with?",
        "Thanks so much for your time! Have a wonderful day!",
    ],
    "hi": [
        "नमस्ते! मैं NovaMart से सिमरन बोल रही हूँ। क्या आपके पास दो मिनट हैं?",
        "बढ़िया! मैंने देखा कि आपके कार्ट में {item} रह गया है। अभी एक लिमिटेड-टाइम ऑफ़र चल रहा है। क्या आप उसके बारे में सुनना चाहेंगे?",
        "शानदार! {item} पर फ़्लैट {pct} प्रतिशत की छूट और No Cost EMI मिल रहा है। क्या हम आपका ऑर्डर पूरा करें?",
        "बहुत बढ़िया! सबसे पहले, कृपया NovaMart app खोलिए।",
        "अब कार्ट सेक्शन पर टैप कीजिए और बताइए जब आप वहाँ पहुँच जाएँ।",
        "अब Proceed to buy पर टैप कीजिए।",
        "बस थोड़ा और! आप एक बार में पेमेंट करना चाहेंगे या No Cost EMI? पेमेंट डिटेल्स सिर्फ़ app में ही डालिए।",
        "ठीक है! app में पेमेंट पूरा कीजिए और मुझे बताइए।",
        "बहुत बढ़िया! आपका {item} {eta} पहुँच जाएगा। क्या मैं और किसी चीज़ में मदद कर सकती हूँ?",
        "आपके समय के लिए धन्यवाद! आपका दिन शुभ हो!",
    ],
}
STEP_TOOLS = {1: "get_cart", 2: "get_offer", 8: "place_order"}
_NEGATIVE = re.compile(r"\b(no|not now|busy|later|nahi|nahin)\b|नहीं|बाद में", re.I)
_OFF_TOPIC = re.compile(r"\b(weather|cricket|joke|movie|news|politics)\b", re.I)
_HUMAN = re.compile(r"\b(human|person|agent|representative)\b", re.I)


class ScriptedDemoLLM:
    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMEvent]:
        facts = _facts(messages[0]["content"])
        users = [m["content"] for m in messages if m["role"] == "user"]
        last_user = users[-1] if users else ""
        lang = _language(users)
        # Step = number of scripted replies so far (deflections don't advance the script).
        step = sum(1 for m in messages if m["role"] == "assistant" and m.get("content") and not _is_deflection(m["content"]))
        if messages[-1]["role"] == "tool":
            tool_msg = messages[-1]
            facts.update(_tool_facts(messages, tool_msg))
            if step == 0 or messages[-2].get("tool_calls", [{}])[0].get("function", {}).get("name") in ("end_call", "handoff_to_human"):
                return
        else:
            if 2 <= step < 8 and _is_negative(last_user):
                yield TextDelta("No problem at all! I'll send you a reminder later. Have a great day!" if lang == "en" else "कोई बात नहीं! मैं आपको बाद में याद दिला दूँगी। आपका दिन शुभ हो!")
                yield ToolCall("call_end", "end_call", json.dumps({"reason": "not_now"}))
                return
            if step == 1 and _is_negative(last_user):
                yield TextDelta("No problem! I'll call you another time. Have a great day!" if lang == "en" else "कोई बात नहीं! मैं फिर कभी कॉल करूँगी। आपका दिन शुभ हो!")
                yield ToolCall("call_end", "end_call", json.dumps({"reason": "not_now"}))
                return
            if last_user and _HUMAN.search(last_user):
                yield TextDelta("Sure, I'll have a colleague call you back shortly.")
                yield ToolCall("call_handoff", "handoff_to_human", "{}")
                return
            if last_user and _OFF_TOPIC.search(last_user):
                yield TextDelta(DEFLECT[lang] + " " + LINES[lang][max(step - 1, 0)].split(". ")[-1])
                return
            tool = STEP_TOOLS.get(step)
            if tool and not (tool == "get_cart" and facts.get("cart")) and not (tool == "get_offer" and facts.get("offer")):
                args = {"payment_mode": "emi" if any("emi" in u.lower() for u in users) else "one_time"} if tool == "place_order" else {}
                yield ToolCall(f"call_{tool}", tool, json.dumps(args))
                return
        if step >= len(LINES[lang]):
            return
        text = LINES[lang][step].format(
            item=_item(facts), pct=(facts.get("offer") or {}).get("discount_pct", 10), eta=_eta(facts)
        )
        for word in text.split(" "):
            yield TextDelta(word + " ")
        if step == len(LINES[lang]) - 1:
            yield ToolCall("call_end", "end_call", json.dumps({"reason": "completed"}))


def _is_negative(text: str) -> bool:
    return bool(text) and bool(_NEGATIVE.search(text)) and "emi" not in text.lower()


def _is_deflection(text: str) -> bool:
    return any(text.startswith(d) for d in DEFLECT.values())


def _language(users: list[str]) -> str:
    lang = "en"
    for u in users:
        low = u.lower()
        if "hindi" in low or "हिंदी" in u:
            lang = "hi"
        elif "english" in low or "इंग्लिश" in u:
            lang = "en"
    return lang


def _facts(system_prompt: str) -> dict[str, Any]:
    idx = system_prompt.find(FACTS_MARKER)
    if idx < 0:
        return {}
    raw = system_prompt[idx + len(FACTS_MARKER) :].split("\n\n", 1)[0].strip()
    try:
        return {k: v for k, v in json.loads(raw).items() if v}
    except json.JSONDecodeError:
        return {}


def _tool_facts(messages: list[dict[str, Any]], tool_msg: dict[str, Any]) -> dict[str, Any]:
    name = messages[-2]["tool_calls"][0]["function"]["name"]
    result = json.loads(tool_msg["content"])
    return {{"get_cart": "cart", "get_offer": "offer", "place_order": "order"}.get(name, name): result}


def _item(facts: dict[str, Any]) -> str:
    items = (facts.get("cart") or {}).get("items") or [{}]
    return items[0].get("short_name", "item")


def _eta(facts: dict[str, Any]) -> str:
    order = facts.get("order") or ((facts.get("orders") or [None])[-1] or {})
    return order.get("delivery_estimate", "soon")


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
