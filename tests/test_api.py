"""HTTP API + scripted conversations (yes / no / not now / off-topic / opt-out / order taking), offline LLM."""

import json

import pytest

from conftest import AGENT_ID, Conversation, parse_sse

HAPPY_PATH = ["Sure", "Yes", "Yes", "done", "done", "done", "Monthly payments please", "done", "No, thanks"]


@pytest.fixture
def client(app_factory):
    return app_factory()


def test_health_and_agent_listing(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    agents = client.get("/api/agents").json()
    assert [a["id"] for a in agents] == [AGENT_ID, "order-assistant"]
    assert {a["persona"]["name"] for a in agents} == {"Natalie"}
    assert {a["persona"]["company"] for a in agents} == {"Sam's Club"}
    assert "guardrails" not in agents[0] and "steps" not in agents[0]
    assert client.get("/api/agents/nope").status_code == 404


def test_ui_files_are_revalidated_so_deploys_never_mix_old_css_with_new_html(client):
    for path in ("/", "/styles.css", "/js/app.js"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"


def test_yes_path_completes_checkout_and_places_fake_order(client):
    c = Conversation(client)
    assert "Natalie from Sam's Club" in c.say()
    tools_seen = []
    for text in HAPPY_PATH:
        c.say(text)
        tools_seen += c.tools
    assert tools_seen == ["get_cart", "get_offer", "place_order", "end_call"]
    assert c.state["ended"] and c.state["end_reason"] == "completed"
    order = c.state["orders"][0]
    assert order["payment_mode"] == "monthly" and order["order_id"].startswith("SC-")
    assert order["total"] == 399.98  # $449.98 - $50 instant savings
    assert "within two business days" in c.history[-3]["content"]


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
    assert "only help with your order" in c.say("What's the football score?")
    assert "$50 in instant savings" in c.say("Okay, yes tell me")


def test_opt_out_ends_call_and_blocks_further_turns(client):
    c = Conversation(client)
    c.say()
    reply = c.say("Don't call me again")
    assert c.state["ended"] and c.state["opted_out"]
    assert "won't receive any more calls" in reply
    c.say("hello?")
    assert any(e["type"] == "error" and e["code"] == "call_ended" for e in c.events)


def test_order_assistant_takes_order_with_change_of_mind_and_upsell(client):
    """The flow from the reference video: name, small talk, options, variant, change, upsell, pickup."""
    c = Conversation(client, agent_id="order-assistant")
    assert c.say().endswith("What's your name?")
    assert "Hi Sudarshan" in c.say("hey Natalie I'm Sudarshan")
    assert "thanks Sudarshan" in c.say("your voice is amazing")
    assert "pepperoni pizza" in c.say("let's do some pizza") and c.tools == ["search_products"]
    assert "whole 16-inch pizza or a slice" in c.say("one pepperoni pizza")
    assert "adding a slice of pepperoni pizza" in c.say("let's do a slice")
    assert "updated that to a whole pepperoni pizza" in c.say("actually make it a whole pizza")
    assert c.tools == ["modify_cart"]
    assert "fountain drink" in c.say("something to go with it maybe")
    c.say("a large fountain drink")
    assert "pickup at the club or delivery" in c.say("that's it")
    reply = c.say("pickup please")
    order = c.state["orders"][0]
    assert order["fulfillment"] == "pickup" and order["total"] == 10.98
    assert "$10.98" in reply and "pickup" in reply
    c.say("no thanks")
    assert c.state["ended"] and c.state["end_reason"] == "completed"


def test_order_assistant_deflects_off_topic(client):
    c = Conversation(client, agent_id="order-assistant")
    c.say()
    c.say("I'm Sam")
    assert c.say("what's the weather like").startswith("I can only help with your order today.")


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
    assert "$50 in instant savings" in c.say("Yes")


# ---------- bring your own key (browser-supplied LLM settings) --------------------------------


@pytest.fixture
def captured_provider(monkeypatch):
    """Replace the real HTTP provider so no request leaves the test; record how it was built."""
    from voice_agent import app as app_module
    from voice_agent.llm import LLMError

    built: list[dict] = []

    class Recorder:
        def __init__(self, **kwargs):
            built.append(kwargs)

        async def stream(self, messages, tools):
            raise LLMError("LLM HTTP 401: Incorrect API key provided: sk-abc***xyz", status=401)
            yield  # pragma: no cover

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", lambda **kw: Recorder(**kw))
    return built


def test_config_reports_providers_and_server_llm(app_factory):
    cfg = app_factory(llm_provider="openai", llm_api_key="").get("/api/config").json()
    assert cfg["server_llm_available"] is False
    assert {"openai", "groq", "gemini", "demo"} <= {p["id"] for p in cfg["providers"]}
    assert "base_url" not in cfg["providers"][0]


def test_key_required_when_server_has_none(app_factory):
    client = app_factory(llm_provider="openai", llm_api_key="")
    r = client.post(f"/api/agents/{AGENT_ID}/turn", json={})
    assert r.status_code == 400 and "API key" in r.json()["detail"]


def test_demo_provider_header_needs_no_key_or_access_code(app_factory):
    client = app_factory(llm_provider="openai", llm_api_key="", demo_access_code="letmein")
    c = Conversation(client, headers={"X-LLM-Provider": "demo"})
    assert "Natalie" in c.say()


def test_user_key_uses_fixed_preset_url_and_skips_access_code(app_factory, captured_provider):
    client = app_factory(llm_provider="openai", llm_api_key="", demo_access_code="letmein")
    headers = {"X-LLM-Provider": "groq", "X-LLM-Key": " gsk_userkey ", "X-LLM-Model": "llama-3.1-8b-instant"}
    r = client.post(f"/api/agents/{AGENT_ID}/turn", json={}, headers=headers)
    assert r.status_code == 200
    assert captured_provider[0]["base_url"] == "https://api.groq.com/openai/v1"
    assert captured_provider[0]["api_key"] == "gsk_userkey"
    assert captured_provider[0]["model"] == "llama-3.1-8b-instant"
    err = next(e for e in parse_sse(r.text) if e["type"] == "error")
    assert err["code"] == "llm_auth"  # a rejected key is reported clearly, not as a generic failure


@pytest.mark.parametrize(
    "headers",
    [
        {"X-LLM-Provider": "http://evil.example", "X-LLM-Key": "k"},
        {"X-LLM-Provider": "openai", "X-LLM-Key": "k", "X-LLM-Model": "gpt 4; rm -rf"},
    ],
)
def test_user_settings_are_validated(app_factory, captured_provider, headers):
    r = app_factory().post(f"/api/agents/{AGENT_ID}/turn", json={}, headers=headers)
    assert r.status_code == 400 and not captured_provider


def test_user_key_never_logged(app_factory, captured_provider, caplog):
    secret = "sk-proj-SUPERSECRETvalue1234567890"
    from voice_agent import llm as llm_module

    class Echo:
        def __init__(self, **kw):
            pass

        async def stream(self, messages, tools):
            raise llm_module.LLMError(f"LLM HTTP 500: upstream echoed {secret}", status=500)
            yield  # pragma: no cover

    import voice_agent.app as app_module

    app_module.OpenAICompatibleProvider = lambda **kw: Echo(**kw)  # monkeypatch fixture restores it
    app_factory().post(f"/api/agents/{AGENT_ID}/turn", json={}, headers={"X-LLM-Provider": "openai", "X-LLM-Key": secret})
    assert secret not in caplog.text and "SUPERSECRET" not in caplog.text


# ---------- natural voice (OpenAI TTS proxy) --------------------------------------------------


@pytest.fixture
def tts_upstream():
    """Mock OpenAI's /audio/speech; records requests so no audio request leaves the test."""
    import httpx

    seen: list[httpx.Request] = []
    status = {"code": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status["code"] != 200:
            return httpx.Response(status["code"], json={"error": {"message": "bad key sk-proj-leak"}})
        return httpx.Response(200, content=b"ID3fake-mp3", headers={"content-type": "audio/mpeg"})

    return seen, status, httpx.MockTransport(handler)


def _tts_client(app_factory, transport, **settings):
    from voice_agent.app import get_tts_transport

    client = app_factory(**settings)
    client.app.dependency_overrides[get_tts_transport] = lambda: transport
    return client


def test_tts_proxies_user_openai_key_and_streams_audio(app_factory, tts_upstream):
    seen, _, transport = tts_upstream
    client = _tts_client(app_factory, transport, llm_provider="openai", llm_api_key="", demo_access_code="code")
    headers = {"X-LLM-Provider": "openai", "X-LLM-Key": "sk-user"}
    r = client.post("/api/tts", json={"text": "Hi, I'm Natalie.", "voice": "nova"}, headers=headers)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and r.content == b"ID3fake-mp3"
    req = seen[0]
    assert str(req.url) == "https://api.openai.com/v1/audio/speech"
    assert req.headers["authorization"] == "Bearer sk-user"
    body = json.loads(req.content)
    assert body["voice"] == "nova" and body["input"] == "Hi, I'm Natalie." and body["response_format"] == "mp3"


@pytest.mark.parametrize(
    "payload,headers,status",
    [
        ({"text": "hi", "voice": "darth"}, {"X-LLM-Provider": "openai", "X-LLM-Key": "k"}, 400),
        ({"text": "x" * 601, "voice": "nova"}, {"X-LLM-Provider": "openai", "X-LLM-Key": "k"}, 422),
        ({"text": "hi", "voice": "nova"}, {"X-LLM-Provider": "groq", "X-LLM-Key": "gsk_k"}, 400),  # not an OpenAI key
        ({"text": "hi", "voice": "nova"}, {}, 400),  # server has no OpenAI key
    ],
)
def test_tts_validates_voice_text_and_key(app_factory, tts_upstream, payload, headers, status):
    seen, _, transport = tts_upstream
    client = _tts_client(app_factory, transport, llm_provider="openai", llm_api_key="")
    assert client.post("/api/tts", json=payload, headers=headers).status_code == status
    assert seen == []


def test_tts_server_key_requires_access_code(app_factory, tts_upstream):
    seen, _, transport = tts_upstream
    client = _tts_client(
        app_factory, transport, llm_provider="openai", llm_base_url="https://api.openai.com/v1", llm_api_key="sk-server", demo_access_code="letmein"
    )
    assert client.get("/api/config").json()["server_tts_available"] is True
    assert client.post("/api/tts", json={"text": "hi"}).status_code == 401
    assert client.post("/api/tts", json={"text": "hi"}, headers={"X-Demo-Code": "letmein"}).status_code == 200
    assert seen[0].headers["authorization"] == "Bearer sk-server"


def test_tts_upstream_rejection_maps_status_without_leaking(app_factory, tts_upstream, caplog):
    _, status, transport = tts_upstream
    status["code"] = 401
    client = _tts_client(app_factory, transport, llm_provider="openai", llm_api_key="")
    r = client.post("/api/tts", json={"text": "hi"}, headers={"X-LLM-Provider": "openai", "X-LLM-Key": "sk-user"})
    assert r.status_code == 401 and "sk-" not in r.text and "sk-user" not in caplog.text
