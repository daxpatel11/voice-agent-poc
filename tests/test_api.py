"""HTTP API + scripted conversations (yes / no / not now / off-topic / opt-out / language), offline LLM."""

import pytest

from conftest import AGENT_ID, Conversation, parse_sse

HAPPY_PATH = ["Sure", "Yes", "Yes", "done", "done", "done", "EMI please", "done", "No, thanks"]


@pytest.fixture
def client(app_factory):
    return app_factory()


def test_health_and_agent_listing(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    agents = client.get("/api/agents").json()
    assert [a["id"] for a in agents] == [AGENT_ID]
    assert agents[0]["persona"]["name"] == "Simran"
    assert "guardrails" not in agents[0] and "steps" not in agents[0]
    assert client.get("/api/agents/nope").status_code == 404


def test_yes_path_completes_checkout_and_places_fake_order(client):
    c = Conversation(client)
    assert "Simran" in c.say()
    tools_seen = []
    for text in HAPPY_PATH:
        c.say(text)
        tools_seen += c.tools
    assert tools_seen == ["get_cart", "get_offer", "place_order", "end_call"]
    assert c.state["ended"] and c.state["end_reason"] == "completed"
    assert c.state["orders"][0]["payment_mode"] == "emi"
    assert "within two working days" in c.history[-3]["content"]


def test_sentences_stream_before_state_and_done(client):
    c = Conversation(client)
    c.say()
    kinds = [e["type"] for e in c.events]
    assert kinds[0] == "sentence" and kinds[-2:] == ["state", "done"]


@pytest.mark.parametrize("answer", ["No", "not now, I'm busy"])
def test_no_or_not_now_closes_politely(client, answer):
    c = Conversation(client)
    c.say()
    c.say("Sure")
    reply = c.say(answer)
    assert c.state["ended"] and c.state["end_reason"] == "not_now"
    assert "Have a great day" in reply
    assert c.state["orders"] == []


def test_off_topic_is_deflected_and_script_resumes(client):
    c = Conversation(client)
    c.say()
    c.say("Sure")
    assert "only help with your cart" in c.say("What's the cricket score?")
    assert "10 percent off" in c.say("Okay, yes tell me")


def test_opt_out_ends_call_and_blocks_further_turns(client):
    c = Conversation(client)
    c.say()
    reply = c.say("Don't call me again")
    assert c.state["ended"] and c.state["opted_out"]
    assert "won't receive any more calls" in reply
    c.say("hello?")
    assert any(e["type"] == "error" and e["code"] == "call_ended" for e in c.events)


def test_language_switch_to_hindi_and_back(client):
    c = Conversation(client)
    c.say()
    reply = c.say("Hindi mein baat karo")
    assert c.state["language"] == "hi" and "कार्ट" in reply
    assert any(e.get("locale") == "hi-IN" for e in c.events)
    c.say("talk in English please")
    assert c.state["language"] == "en"


def test_tampered_or_foreign_state_is_rejected(client, app_factory):
    c = Conversation(client)
    c.say()
    bad = client.post(f"/api/agents/{AGENT_ID}/turn", json={"history": [], "state": c.token[:-3] + "abc", "user_text": "hi"})
    assert bad.status_code == 400
    other = app_factory(state_secret="different")
    assert other.post(f"/api/agents/{AGENT_ID}/turn", json={"state": c.token, "user_text": "hi"}).status_code == 400


def test_demo_access_code_is_enforced(app_factory):
    client = app_factory(demo_access_code="letmein")
    assert client.get("/api/config").json()["access_code_required"] is True
    assert client.post(f"/api/agents/{AGENT_ID}/turn", json={}).status_code == 401
    ok = client.post(f"/api/agents/{AGENT_ID}/turn", json={}, headers={"X-Demo-Code": "letmein"})
    assert ok.status_code == 200 and parse_sse(ok.text)[-1]["type"] == "done"


def test_server_keeps_nothing_between_turns(app_factory):
    """A fresh app instance (like another serverless instance) continues the call from the token alone."""
    c = Conversation(app_factory())
    c.say()
    c.say("Sure")
    c.client = app_factory()
    assert "10 percent off" in c.say("Yes")
