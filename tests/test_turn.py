"""Turn orchestration with a mocked LLM (no network)."""

import json

import pytest

from voice_agent.llm import FakeLLM, LLMError, TextDelta, ToolCall
from voice_agent.turn import Message, new_state, run_turn


async def collect(agent, repo, llm, user_text="", history=None, state=None):
    state = state or new_state(agent)
    events = [ev async for ev in run_turn(agent, state, history or [], user_text, llm, repo)]
    return events, state


def of(events, kind):
    return [e for e in events if e["type"] == kind]


async def test_greeting_turn_uses_yaml_persona_steps_and_guardrails(agent, repo):
    llm = FakeLLM([[TextDelta("Hi! I'm Simran "), TextDelta("from NovaMart. Got a minute?")]])
    events, state = await collect(agent, repo, llm)
    assert [e["text"] for e in of(events, "sentence")] == ["Hi!", "I'm Simran from NovaMart.", "Got a minute?"]
    system = llm.calls[0][0]["content"]
    assert "You are Simran" in system and "[proceed_to_buy]" in system
    assert "Never ask for, accept, repeat, or store card numbers" in system
    assert "Start with step 1" in system
    assert len(llm.calls[0]) == 1  # no empty user message on the first turn
    assert state.turns == 1 and events[-1]["type"] == "end"


async def test_tool_round_trip_feeds_result_back_and_caches_fact(agent, repo):
    llm = FakeLLM([[ToolCall("c1", "get_cart", "{}")], [TextDelta("You left an iPad mini in your cart. Want a deal?")]])
    events, state = await collect(agent, repo, llm, "sure", history=[Message(role="assistant", content="Hi!")])
    assert of(events, "tool")[0]["name"] == "get_cart"
    second = llm.calls[1]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "get_cart"
    assert json.loads(second[-1]["content"])["items"][0]["short_name"] == "iPad mini"
    assert state.facts["cart"]["found"] is True
    assert of(events, "sentence")[0]["text"].startswith("You left")


async def test_disallowed_tool_is_refused(agent, repo):
    llm = FakeLLM([[ToolCall("c1", "book_slot", "{}")], [TextDelta("Sorry about that.")]])
    events, _ = await collect(agent, repo, llm, "hi")
    assert "not allowed" in of(events, "tool")[0]["result"]["error"]


async def test_not_now_closes_politely_and_ends_call_without_extra_round(agent, repo):
    llm = FakeLLM([[TextDelta("No problem, I'll remind you later. Bye!"), ToolCall("c1", "end_call", '{"reason":"not_now"}')]])
    events, state = await collect(agent, repo, llm, "not now, I'm busy")
    assert state.ended and state.end_reason == "not_now"
    assert len(llm.calls) == 1


async def test_opt_out_is_deterministic_and_never_calls_llm(agent, repo):
    llm = FakeLLM([])
    events, state = await collect(agent, repo, llm, "please stop calling me")
    assert llm.calls == []
    assert state.ended and state.opted_out and state.end_reason == "opt_out"
    assert "won't receive any more calls" in of(events, "sentence")[0]["text"]


async def test_card_details_are_redacted_before_reaching_llm(agent, repo):
    llm = FakeLLM([[TextDelta("Please don't share card details on a call.")]])
    events, state = await collect(agent, repo, llm, "my card number is 4111 1111 1111 1111")
    sent = json.dumps(llm.calls[0])
    assert "4111" not in sent and "[redacted]" in sent
    assert "tried to say payment details" in llm.calls[0][0]["content"]
    assert of(events, "user_redacted") and state.payment_data_blocked == 1


async def test_language_switch_to_hindi_updates_state_and_locale(agent, repo):
    llm = FakeLLM([[TextDelta("ज़रूर! अब हम हिंदी में बात करेंगे।")]])
    events, state = await collect(agent, repo, llm, "Hindi mein baat karo")
    assert state.language == "hi"
    assert of(events, "sentence")[0]["locale"] == "hi-IN"


async def test_llm_failure_degrades_gracefully(agent, repo):
    class Broken:
        async def stream(self, messages, tools):
            raise LLMError("boom")
            yield  # pragma: no cover

    events, state = await collect(agent, repo, Broken(), "hello")
    assert of(events, "error")[0]["code"] == "llm_error"
    assert "trouble" in of(events, "sentence")[0]["text"]
    assert not state.ended and state.turns == 1


async def test_ended_call_rejects_further_turns(agent, repo):
    state = new_state(agent)
    state.ended = True
    events, _ = await collect(agent, repo, FakeLLM([]), "hello?", state=state)
    assert of(events, "error")[0]["code"] == "call_ended"


@pytest.mark.parametrize("bad_history_len", [100])
async def test_history_is_capped(agent, repo, bad_history_len):
    history = [Message(role="user" if i % 2 else "assistant", content="x" * 5000) for i in range(bad_history_len)]
    llm = FakeLLM([[TextDelta("ok.")]])
    await collect(agent, repo, llm, "hi", history=history)
    sent = llm.calls[0]
    assert len(sent) <= 1 + 40 + 1
    assert all(len(m["content"]) <= 1000 for m in sent[1:-1])


async def test_metrics_event_reports_llm_and_tool_spans(agent, repo):
    from voice_agent.llm import FakeLLM, TextDelta, ToolCall
    from voice_agent.turn import new_state, run_turn

    llm = FakeLLM([[ToolCall("c1", "get_cart", "{}")], [TextDelta("You left an iPad mini. Want a deal?")]])
    events = [e async for e in run_turn(agent, new_state(agent), [], "", llm, repo)]
    metrics = next(e for e in events if e["type"] == "metrics")
    assert [s["kind"] for s in metrics["spans"]] == ["llm", "tool", "llm"]
    assert metrics["spans"][0]["tool_calls"] == ["get_cart"]
    assert all(s["end_ms"] >= s["start_ms"] for s in metrics["spans"])
    assert metrics["spans"][2]["first_token_ms"] is not None and metrics["first_sentence_ms"] is not None
    assert metrics["trace_id"].endswith("-t1")
    assert events[-1]["type"] == "end"  # metrics comes right before the (internal) end event
