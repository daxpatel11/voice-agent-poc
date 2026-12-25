"""One conversational turn: stateless. Input = history + signed state + user text; output = streamed events."""

from __future__ import annotations

import json
import re
import logging
import time
from typing import Any, AsyncIterator, Literal

from pydantic import BaseModel, Field

from .agents import AgentConfig
from .llm import LLMError, LLMProvider, TextDelta, ToolCall
from .prompt import build_call_context, build_system_prompt, with_call_context
from .providers import scrub_secrets
from .repository import Repository
from .state import CallState
from .text import SentenceSplitter, detect_lang, is_opt_out, redact_payment_data
from .tools import ToolContext, tools_for

log = logging.getLogger("voice_agent.turn")

MAX_HISTORY_MESSAGES = 40
MAX_MESSAGE_CHARS = 1000
MAX_USER_TEXT_CHARS = 500
MAX_TOOL_ROUNDS = 4
MAX_TURNS_PER_CALL = 60

# Spoken while a tool runs and the LLM's next round is pending, so the caller doesn't hear dead air.
# Only used when the model called a tool before saying anything this turn.
# Spoken while a tool runs (only if the model said nothing first this round), so the caller never hears dead
# air. Several natural options per tool; pick_hold_phrase avoids repeating one already said in this call.
HOLD_PHRASES: dict[str, tuple[str, ...]] = {
    "get_cart": ("Let me pull up your cart.", "One sec, I'm opening your cart.", "Let me take a quick look at your cart."),
    "get_offer": ("Let me see what I can do on the price.", "One moment, I'm checking the offers on that.", "Let me check for a better deal."),
    "get_payment_due": ("Let me pull up your account.", "One moment, I'm checking your balance."),
    "place_order": ("Okay, placing that now.", "Alright, putting that order through.", "One moment while I place that."),
    "book_slot": ("Let me lock that in.", "One sec, I'm booking that slot.", "Okay, reserving that for you."),
    "search_products": ("Let me check.", "One sec, let me look."),
    "get_recommendations": ("Let me check.", "One sec, let me look."),
    "add_item_to_cart": ("Got it.", "Sure, adding that."),
    "modify_cart": ("Got it.", "Sure, updating that."),
}


def pick_hold_phrase(tool: str, history: list[Message]) -> str | None:
    """A hold phrase for `tool` that the caller hasn't heard yet this call (falls back to reusing one)."""
    options = HOLD_PHRASES.get(tool)
    if not options:
        return None
    said = " ".join(m.content for m in history if m.role == "assistant")
    fresh = [p for p in options if p not in said] or list(options)
    return fresh[len(history) % len(fresh)]

CANNED = {
    "opt_out": {
        "en": "I'm sorry for the trouble. You won't receive any more calls about this. Have a good day.",
        "hi": "माफ़ कीजिए, असुविधा के लिए खेद है। आपको इस बारे में अब कोई कॉल नहीं आएगी। आपका दिन शुभ हो।",
    },
    "too_long": {
        "en": "We've been talking for a while, so I'll let you go. A colleague can help you anytime. Goodbye!",
        "hi": "हमारी बात काफ़ी देर से हो रही है, मैं आपको अब छोड़ती हूँ। कोई भी मदद चाहिए तो हमें कॉल करें। धन्यवाद!",
    },
    "goodbye": {
        "en": "Alright then! Thanks so much for your time. If you need anything, feel free to call us back. Have a great day!",
        "hi": "ठीक है! आपके समय के लिए बहुत धन्यवाद। कोई भी मदद चाहिए तो हमें फिर से कॉल करें। आपका दिन शुभ हो!",
    },
    "llm_error": {
        "en": "Sorry, I'm having a little trouble on my end. Could you say that again?",
        "hi": "माफ़ कीजिए, मेरी तरफ़ थोड़ी दिक्कत आ रही है। क्या आप फिर से बोल सकते हैं?",
    },
}


def _llm_error_event(exc: Exception) -> dict[str, Any]:
    status = exc.status if isinstance(exc, LLMError) else None
    if status in (401, 403):
        return {"type": "error", "code": "llm_auth", "message": "The AI provider rejected the API key. Check it in Settings."}
    if status == 429:
        return {"type": "error", "code": "llm_rate_limit", "message": "The AI provider says you're out of quota or rate limited."}
    if status in (400, 404):
        return {"type": "error", "code": "llm_request", "message": "The AI provider rejected the request. Check the model name in Settings."}
    return {"type": "error", "code": "llm_error", "message": "The language model is unavailable."}


class Message(BaseModel):
    """One transcript line sent by the browser: who spoke (user/assistant) and what was said."""
    role: Literal["user", "assistant"]
    content: str


class TurnRequest(BaseModel):
    """Body of POST /api/agents/{id}/turn: full history, signed state token from the last turn, and the new user text."""
    history: list[Message] = Field(default_factory=list)
    state: str | None = None  # signed state token from the previous turn; null on the first turn
    user_text: str = ""


def new_state(agent: AgentConfig) -> CallState:
    return CallState(agent_id=agent.id, customer_id=agent.customer_id, language=agent.default_language)


# The browser marks replies the customer cut off: "<what was heard> … [interrupted by user at 01:34]".
# The marker must never reach the LLM inside its own messages, or it learns to write (and speak) it.
INTERRUPT_MARKER = re.compile(r"\s*…?\s*\[\s*interrupted by (?:the )?user[^\]]*\]?", re.IGNORECASE)


def strip_interrupt_marker(text: str) -> str:
    return INTERRUPT_MARKER.sub("", text).strip()


def _sanitize_history(history: list[Message]) -> tuple[list[dict[str, str]], str | None]:
    """Returns (messages for the LLM, what the customer heard if the last reply was cut off)."""
    out = []
    cut_off: str | None = None
    for m in history[-MAX_HISTORY_MESSAGES:]:
        content = m.content[:MAX_MESSAGE_CHARS]
        if m.role == "user":
            content, _ = redact_payment_data(content)
        else:
            clean = strip_interrupt_marker(content)
            cut_off = clean if clean != content.strip() else None
            content = clean
        if content:
            out.append({"role": m.role, "content": content})
    return out, cut_off


def _sentence_event(text: str, state: CallState, agent: AgentConfig) -> dict[str, Any]:
    lang = detect_lang(text, default=state.language)
    return {"type": "sentence", "text": text, "lang": lang, "locale": agent.language(lang).speech_locale}


async def run_turn(
    agent: AgentConfig,
    state: CallState,
    history: list[Message],
    user_text: str,
    llm: LLMProvider,
    repo: Repository,
) -> AsyncIterator[dict[str, Any]]:
    """Yields events: user_redacted?, tool*, sentence*, error?, then final 'end' with the new state.

    The caller (API layer) signs the state from the final event before sending it to the browser.
    """
    t0 = time.perf_counter()
    first_sentence_ms: float | None = None
    reply_parts: list[str] = []
    tools_used: list[str] = []
    notes: list[str] = []
    spans: list[dict[str, Any]] = []  # server-side stage timings for the pipeline view

    def ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    if state.ended:
        yield {"type": "error", "code": "call_ended", "message": "This call has already ended."}
        yield {"type": "end", "state": state, "reply": ""}
        return

    user_text = user_text.strip()[:MAX_USER_TEXT_CHARS]
    if user_text:
        user_text, redacted = redact_payment_data(user_text)
        if redacted:
            state.payment_data_blocked += 1
            yield {"type": "user_redacted", "text": user_text}
            notes.append(
                "The customer just tried to say payment details (redacted). Politely tell them never to share "
                "card numbers, CVV or OTP on a call, and to enter payment details only inside the app."
            )

    def canned(key: str) -> dict[str, Any]:
        text = CANNED[key].get(state.language, CANNED[key]["en"])
        reply_parts.append(text)
        return _sentence_event(text, state, agent)

    # Deterministic guardrails first: they must work even if the LLM misbehaves or is down.
    if user_text and is_opt_out(user_text):
        state.ended, state.opted_out, state.end_reason = True, True, "opt_out"
        spans.append({"kind": "guard", "name": "opt-out (no LLM)", "start_ms": ms(), "end_ms": ms()})
        yield canned("opt_out")
    elif state.turns >= MAX_TURNS_PER_CALL:
        state.ended, state.end_reason = True, "max_turns"
        spans.append({"kind": "guard", "name": "max turns (no LLM)", "start_ms": ms(), "end_ms": ms()})
        yield canned("too_long")
    else:
        if not history and not user_text:
            notes.append("The call just connected. Start with step 1 of the script.")
        tools = tools_for(agent.tools)
        tool_schemas = [t.schema() for t in tools.values()]
        past, cut_off = _sanitize_history(history)
        if cut_off is not None:
            notes.append(
                "The customer talked over your last reply, so they only heard: "
                f"\"{cut_off}\". Answer what they just said; don't repeat the whole reply."
            )
        # Static system prompt + append-only history first, per-turn context last: keeps the prefix cacheable.
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(agent)},
            *past,
            {"role": "user", "content": with_call_context(build_call_context(agent, state, notes), user_text)},
        ]
        ctx = ToolContext(repo=repo, state=state)
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                splitter = SentenceSplitter()
                round_text = ""
                calls: list[ToolCall] = []
                span: dict[str, Any] = {"kind": "llm", "name": f"LLM round {sum(sp['kind'] == 'llm' for sp in spans) + 1}", "start_ms": ms(), "first_token_ms": None}
                spans.append(span)
                # Tools are always sent: providers (e.g. Sarvam) reject a history with tool calls but no tools (HTTP 400).
                # After end_call the model may only say goodbye; any further tool calls are ignored below.
                ended_before_round = state.ended
                async for ev in llm.stream(messages, tool_schemas):
                    if span["first_token_ms"] is None:
                        span["first_token_ms"] = ms()
                    if isinstance(ev, TextDelta):
                        round_text += ev.text
                        for sentence in splitter.feed(ev.text):
                            sentence = strip_interrupt_marker(sentence)
                            if not sentence:
                                continue
                            if first_sentence_ms is None:
                                first_sentence_ms = (time.perf_counter() - t0) * 1000
                            yield _sentence_event(sentence, state, agent)
                    elif isinstance(ev, ToolCall):
                        calls.append(ev)
                for sentence in splitter.flush():
                    sentence = strip_interrupt_marker(sentence)
                    if not sentence:
                        continue
                    if first_sentence_ms is None:
                        first_sentence_ms = (time.perf_counter() - t0) * 1000
                    yield _sentence_event(sentence, state, agent)
                span["end_ms"] = ms()
                span["tool_calls"] = [c.name for c in calls]
                round_text = strip_interrupt_marker(round_text)
                if round_text:
                    reply_parts.append(round_text)
                if not calls or ended_before_round:
                    break
                hold = pick_hold_phrase(calls[0].name, history) if user_text and first_sentence_ms is None else None
                if hold:
                    first_sentence_ms = (time.perf_counter() - t0) * 1000
                    spans.append({"kind": "guard", "name": f"hold phrase while {calls[0].name} runs", "start_ms": ms(), "end_ms": ms()})
                    reply_parts.append(hold)
                    round_text = hold
                    yield _sentence_event(hold, state, agent)
                messages.append(
                    {
                        "role": "assistant",
                        "content": round_text or None,
                        "tool_calls": [
                            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
                            for c in calls
                        ],
                    }
                )
                for call in calls:
                    args = call.parsed_args()
                    if call.name == "end_call" and "end_call" in tools_used:
                        messages.append({"role": "tool", "tool_call_id": call.id, "content": '{"ok": true, "note": "Already ending."}'})
                        continue
                    tool = tools.get(call.name)
                    tool_span = {"kind": "tool", "name": call.name, "start_ms": ms()}
                    try:
                        result = tool.handler(ctx, args) if tool else {"error": f"Tool {call.name!r} is not allowed."}
                    except Exception as exc:  # noqa: BLE001 - a broken tool must not kill the call
                        log.exception("tool %s failed", call.name)
                        result = {"error": f"Tool failed: {exc.__class__.__name__}"}
                    tool_span["end_ms"] = ms()
                    spans.append(tool_span)
                    tools_used.append(call.name)
                    yield {"type": "tool", "name": call.name, "args": args, "result": result}
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, ensure_ascii=False)})
                if state.ended and reply_parts:
                    break  # goodbye already spoken; no need for another LLM round
        except Exception as exc:  # noqa: BLE001
            if spans and "end_ms" not in spans[-1]:
                spans[-1]["end_ms"] = ms()
                spans[-1]["error"] = True
            log.warning(
                "LLM failure on call %s provider_id=%s model=%s: %s",
                state.call_id,
                getattr(llm, "provider_id", "unknown"),
                getattr(llm, "model", "unknown"),
                scrub_secrets(str(exc)) if isinstance(exc, LLMError) else type(exc).__name__,
            )
            yield _llm_error_event(exc)
            if not reply_parts:
                yield canned("goodbye" if state.ended else "llm_error")

    reply = " ".join(reply_parts)
    if reply:
        detected = detect_lang(reply, default=state.language)
        if any(lang.code == detected for lang in agent.languages):
            state.language = detected
    state.turns += 1
    log.info(
        json.dumps(
            {
                "event": "turn",
                "agent": agent.id,
                "provider_id": getattr(llm, "provider_id", "unknown"),
                "model": getattr(llm, "model", "unknown"),
                "call_id": state.call_id,
                "turn": state.turns,
                "first_sentence_ms": round(first_sentence_ms) if first_sentence_ms else None,
                "total_ms": round((time.perf_counter() - t0) * 1000),
                "trace_id": f"{state.call_id}-t{state.turns}",
                "tools": tools_used,
                "spans": spans,
                "ended": state.ended,
                "language": state.language,
            }
        )
    )
    yield {
        "type": "metrics",
        "trace_id": f"{state.call_id}-t{state.turns}",
        "first_sentence_ms": round(first_sentence_ms, 1) if first_sentence_ms is not None else None,
        "total_ms": ms(),
        "spans": spans,
    }
    yield {"type": "end", "state": state, "reply": reply}
