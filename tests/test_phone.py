"""Telephony: Twilio webhook signing, outbound allowlist, and a full Media Stream call with fake STT/TTS."""

import asyncio
import base64
import json
import queue
import time

import httpx
import pytest

from voice_agent import phone
from voice_agent.phone import (
    get_stt_factory,
    get_tts_factory,
    get_twilio_transport,
    make_stream_token,
    twilio_signature,
    verify_stream_token,
)

BASE = "https://demo.example.com"
PHONE = dict(
    twilio_account_sid="AC123",
    twilio_auth_token="twilio-token",
    twilio_phone_number="+15550100000",
    public_base_url=BASE,
    deepgram_api_key="dg-key",
    phone_allowed_numbers=("+919876543210",),
)


class FakeSTT:
    """Transcripts pushed from the test thread, consumed on the server's event loop."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.audio = 0

    async def send(self, audio: bytes) -> None:
        self.audio += len(audio)

    async def events(self):
        while True:
            try:
                ev = self.q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        pass

    def say(self, text: str, final: bool = True) -> None:
        self.q.put({"type": "transcript", "text": text, "is_final": final, "speech_final": final})


async def fake_tts(text: str):
    # Two chunks per sentence so barge-in can land mid-sentence; payload is the text itself for assertions.
    half = len(text) // 2
    for part in (text[:half], text[half:]):
        await asyncio.sleep(0)
        yield part.encode()


@pytest.fixture
def phone_app(app_factory):
    def build(**overrides):
        client = app_factory(**{**PHONE, **overrides})
        stt = FakeSTT()
        client.app.dependency_overrides[get_stt_factory] = lambda: (lambda key: _ret(stt, key))
        client.app.dependency_overrides[get_tts_factory] = lambda: (lambda key, voice: fake_tts)
        phone._pending.clear()
        return client, stt

    return build


async def _ret(stt, key):
    stt.key = key
    return stt


def signed_post(client, path, params, token="twilio-token"):
    sig = twilio_signature(BASE + path, params, token)
    return client.post(path, data=params, headers={"X-Twilio-Signature": sig})


def test_status_reports_missing_config(app_factory):
    body = app_factory().get("/api/phone/status").json()
    assert body["enabled"] is False and "TWILIO_ACCOUNT_SID" in body["missing"] and body["number"] == ""


def test_voice_webhook_requires_valid_twilio_signature_and_returns_stream_twiml(phone_app):
    client, _ = phone_app()
    params = {"CallSid": "CA1", "From": "+919876543210", "To": "+15550100000", "Direction": "inbound"}
    bad = client.post("/api/phone/voice", data=params, headers={"X-Twilio-Signature": "nope"})
    assert bad.status_code == 403
    ok = signed_post(client, "/api/phone/voice?agent=cart-recovery", params)
    assert ok.status_code == 200 and ok.headers["content-type"].startswith("application/xml")
    assert '<Stream url="wss://demo.example.com/api/phone/media">' in ok.text
    assert '<Parameter name="agent" value="cart-recovery" />' in ok.text


def test_stream_token_is_bound_to_the_call_and_expires():
    token = make_stream_token("CA1", "s", now=1000)
    assert verify_stream_token(token, "CA1", "s", now=1001)
    assert not verify_stream_token(token, "CA2", "s", now=1001)
    assert not verify_stream_token(token, "CA1", "s", now=1000 + 10_000)


def test_outbound_call_only_dials_allowlisted_numbers(phone_app):
    client, _ = phone_app()
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(dict(httpx.QueryParams(request.content.decode())))
        return httpx.Response(201, json={"sid": "CA999", "status": "queued"})

    client.app.dependency_overrides[get_twilio_transport] = lambda: httpx.MockTransport(handler)
    assert client.post("/api/phone/call", json={"to": "+14155550123"}).status_code == 403
    assert client.post("/api/phone/call", json={"to": "12345"}).status_code == 400
    r = client.post("/api/phone/call", json={"to": "+91 98765-43210"})
    assert r.json() == {"call_sid": "CA999", "status": "queued"}
    assert sent[0]["To"] == "+919876543210" and sent[0]["From"] == "+15550100000"
    assert sent[0]["Url"] == f"{BASE}/api/phone/voice?agent=cart-recovery"


class Twilio:
    """Plays Twilio's side of a Media Stream: collects what the agent says, acknowledges marks."""

    def __init__(self, ws):
        self.ws, self.audio, self.cleared = ws, b"", 0

    def start(self, token, call_sid="CA1", **extra):
        self.ws.send_text(json.dumps({"event": "connected"}))
        self.ws.send_text(json.dumps({"event": "start", "start": {
            "streamSid": "MZ1", "callSid": call_sid, "customParameters": {"agent": "cart-recovery", "token": token, **extra}}}))
        self.ws.send_text(json.dumps({"event": "media", "media": {"track": "inbound", "payload": base64.b64encode(b"\xff" * 160).decode()}}))

    def until_mark(self, ack=True):
        """Reads until the next sentence-complete mark; returns the sentence text."""
        start = len(self.audio)
        while True:
            msg = json.loads(self.ws.receive_text())
            assert msg["streamSid"] == "MZ1"
            if msg["event"] == "media":
                self.audio += base64.b64decode(msg["media"]["payload"])
            elif msg["event"] == "clear":
                self.cleared += 1
            elif msg["event"] == "mark":
                if ack:
                    self.ws.send_text(json.dumps({"event": "mark", "mark": msg["mark"]}))
                return self.audio[start:].decode()

    def until_said(self, text):
        said = ""
        while text not in said:
            said += " " + self.until_mark()
        return said

    def until_clear(self):
        while json.loads(self.ws.receive_text())["event"] != "clear":
            pass


def test_media_stream_call_greets_answers_handles_barge_in_and_hangs_up(phone_app):
    client, stt = phone_app()
    with client.websocket_connect("/api/phone/media") as ws:
        tw = Twilio(ws)
        tw.start(make_stream_token("CA1", "test-secret"))
        tw.until_said("couple of minutes to chat?")

        stt.say("Sure")
        reply = tw.until_mark(ack=False)  # sentence sent but the caller hasn't heard it finish
        assert reply
        stt.say("wait, how much is it", final=False)  # caller talks over her
        tw.until_clear()

        stt.say("Please stop calling me")  # deterministic opt-out guardrail → goodbye → hang up
        tw.until_said("Have a good day.")
        deadline = time.time() + 5
        with pytest.raises(Exception):  # server closes the stream after the goodbye played
            while time.time() < deadline:
                tw.until_mark()
    assert stt.audio == 160


def test_media_stream_rejects_streams_not_started_by_our_webhook(phone_app):
    client, _ = phone_app()
    with client.websocket_connect("/api/phone/media") as ws:
        Twilio(ws).start("123.forged")
        with pytest.raises(Exception):
            ws.receive_text()


@pytest.mark.asyncio
async def test_barge_in_keeps_only_what_the_caller_heard(agent, repo):
    from voice_agent.demo_llm import ScriptedDemoLLM
    from voice_agent.phone import PhoneCall

    sent: list[dict] = []

    async def send(msg):
        sent.append(msg)

    async def hangup():
        pass

    call = PhoneCall(send, hangup, agent, ScriptedDemoLLM(), repo, fake_tts)
    call.start()
    await call.turn_task
    await call.on_mark(f"{call.gen}:{len(call.spoken)}")  # greeting fully heard
    await call.on_transcript("Sure", True, True)
    await call.turn_task
    assert len(call.spoken) >= 1 and call.heard == 0
    await call.on_transcript("hold on what's the price", False, False)
    assert sent[-1] == {"event": "clear"}
    roles = [m.role for m in call.history]
    # Nothing of the second reply was heard: it's dropped and "Sure" carries into the next turn.
    assert roles == ["assistant"] and call.carry == "Sure"


USER_SID = "AC" + "a" * 32
BYOK_HEADERS = {
    "X-Twilio-Sid": USER_SID,
    "X-Twilio-Token": "user-token",
    "X-Twilio-From": "+15550199999",
    "X-Deepgram-Key": "user-dg",
    "X-LLM-Provider": "demo",
}


def _twilio_mock(client, sent):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), request.headers["authorization"], dict(httpx.QueryParams(request.content.decode()))))
        return httpx.Response(201, json={"sid": "CA42", "status": "queued"})

    client.app.dependency_overrides[get_twilio_transport] = lambda: httpx.MockTransport(handler)


def test_byok_call_uses_the_users_twilio_and_deepgram_keys_end_to_end(phone_app):
    # Server has no Twilio/Deepgram of its own: only a public URL.
    client, stt = phone_app(twilio_account_sid="", twilio_auth_token="", twilio_phone_number="", deepgram_api_key="",
                            phone_allowed_numbers=())
    assert client.get("/api/phone/status").json()["byok"] is True
    sent = []
    _twilio_mock(client, sent)
    r = client.post("/api/phone/call", json={"to": "+14155550123", "voice": "aura-2-luna-en"}, headers=BYOK_HEADERS)
    assert r.status_code == 200, r.text
    url, auth, form = sent[0]
    assert f"/Accounts/{USER_SID}/Calls.json" in url and form["From"] == "+15550199999"
    answer = form["Url"].removeprefix(BASE)
    params = {"CallSid": "CA42", "From": "+15550199999", "To": "+14155550123", "Direction": "outbound-api"}
    assert signed_post(client, answer, params, token="twilio-token").status_code == 403  # server token: wrong account
    twiml = signed_post(client, answer, params, token="user-token")
    assert twiml.status_code == 200 and '<Parameter name="pc"' in twiml.text
    pid = answer.split("pc=")[1]

    with client.websocket_connect("/api/phone/media") as ws:
        tw = Twilio(ws)
        tw.start(make_stream_token("CA42", "test-secret"), call_sid="CA42", pc=pid)
        tw.until_said("couple of minutes to chat?")
    assert stt.key == "user-dg"
    assert pid not in phone._pending  # keys are dropped once the stream starts


def test_byok_call_validation(phone_app):
    client, _ = phone_app(demo_access_code="letmein")
    sent = []
    _twilio_mock(client, sent)
    call = lambda **h: client.post("/api/phone/call", json={"to": "+14155550123"}, headers={**BYOK_HEADERS, **h})
    assert call(**{"X-Twilio-Sid": "not-a-sid"}).status_code == 400
    assert call(**{"X-Deepgram-Key": ""}).status_code == 400
    assert call(**{"X-Twilio-From": "123"}).status_code == 400
    # Using the server's own LLM needs the access code; the user's own key or the demo doesn't.
    assert call(**{"X-LLM-Provider": ""}).status_code == 401
    assert call().status_code == 200 and not sent[0][2]["To"] in ()
    no_url, _ = phone_app(public_base_url="")
    assert no_url.post("/api/phone/call", json={"to": "+14155550123"}, headers=BYOK_HEADERS).status_code == 503


def test_byok_media_stream_rejects_a_pending_call_from_another_call_sid(phone_app):
    client, _ = phone_app()
    _twilio_mock(client, [])
    client.post("/api/phone/call", json={"to": "+14155550123"}, headers=BYOK_HEADERS)
    pid = next(iter(phone._pending))
    with client.websocket_connect("/api/phone/media") as ws:
        Twilio(ws).start(make_stream_token("CA_OTHER", "test-secret"), call_sid="CA_OTHER", pc=pid)
        with pytest.raises(Exception):
            ws.receive_text()
