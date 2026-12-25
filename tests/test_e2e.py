"""Playwright end-to-end tests against a real server (offline scripted LLM) in local Chrome.

Speech APIs are replaced in the page with deterministic fakes so the voice loop (partials, end-of-speech,
TTS queue, barge-in, pause/resume, natural-voice fallback) is tested without a microphone or speakers.

Run: uv run pytest -m e2e   (uses the installed Google Chrome; set PW_CHANNEL=chromium to use bundled Chromium)
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytestmark = pytest.mark.e2e
playwright_sync = pytest.importorskip("playwright.sync_api")
expect = playwright_sync.expect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKE_SPEECH = r"""
(() => {
  window.__spoken = []; window.__cancels = 0; window.__ttsMs = 120;
  let current = null;
  const synth = {
    get speaking() { return !!current; },
    getVoices: () => [],
    addEventListener() {},
    speak(u) {
      current = u; window.__spoken.push({ text: u.text, lang: u.lang });
      setTimeout(() => { if (current === u) { u.onstart && u.onstart(); u.onboundary && u.onboundary(); } }, 5);
      setTimeout(() => { if (current === u) { current = null; u.onend && u.onend(); } }, window.__ttsMs);
    },
    cancel() { window.__cancels++; const u = current; current = null; if (u && u.onerror) u.onerror({ error: "interrupted" }); },
  };
  Object.defineProperty(window, "speechSynthesis", { value: synth, configurable: true });

  window.__recs = [];
  class FakeRecognition {
    constructor() { this.lang = "en-US"; window.__recs.push(this); }
    start() { this.running = true; window.__rec = this; }
    stop() { this.abort(); }
    abort() { if (!this.running) return; this.running = false; setTimeout(() => this.onend && this.onend(), 0); }
    emit(text, isFinal) {
      const alt = [{ transcript: text }]; alt.isFinal = isFinal;
      this.onresult && this.onresult({ resultIndex: 0, results: [alt] });
    }
  }
  window.SpeechRecognition = FakeRecognition;
  window.webkitSpeechRecognition = FakeRecognition;
  window.__partial = (t) => window.__rec && window.__rec.running && window.__rec.emit(t, false);
  window.__say = (t) => { if (!window.__rec || !window.__rec.running) return false; window.__rec.emit(t, false); window.__rec.emit(t, true); return true; };
})();
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(**env_overrides):
    port = _free_port()
    env = dict(os.environ, STATE_SECRET="e2e", DEMO_ACCESS_CODE="", LLM_API_KEY="", **env_overrides)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.index:app", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/health", timeout=0.5)
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("server did not start")
    yield url
    proc.terminate()
    proc.wait(5)


@pytest.fixture(scope="module")
def base_url():
    yield from _serve(LLM_PROVIDER="fake")


@pytest.fixture(scope="module")
def keyless_url():
    """A deployment with no server-side key: users must bring their own (or pick the scripted demo)."""
    yield from _serve(LLM_PROVIDER="openai")


@pytest.fixture(scope="module")
def pw():
    with playwright_sync.sync_playwright() as p:
        yield p


@pytest.fixture(scope="module")
def browser(pw):
    channel = os.environ.get("PW_CHANNEL", "chrome")
    b = pw.chromium.launch(
        channel=None if channel == "chromium" else channel,
        args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required"],
    )
    yield b
    b.close()


@pytest.fixture
def page(browser, base_url):
    ctx = browser.new_context(base_url=base_url, permissions=["microphone"])
    ctx.add_init_script(FAKE_SPEECH)
    pg = ctx.new_page()
    pg.goto("/")
    yield pg
    ctx.close()


def say(page, text):
    page.wait_for_function("() => window.__rec && window.__rec.running")
    assert page.evaluate("t => window.__say(t)", text)


def agent_bubbles(page):
    return page.locator("#transcript .bubble-agent")


def wait_listening(page):
    expect(page.locator("#status")).to_have_text("Listening…")


def test_idle_layout_matches_demo(page):
    expect(page.locator("#agent-title")).to_have_text("Cart Recovery Nudge")
    expect(page.locator("#persona-name")).to_have_text("Natalie")
    expect(page.locator("#status")).to_have_text("Press Start Speaking to call Natalie.")
    expect(page.locator("#transcript-heading")).to_have_text("Illustrative transcript")
    expect(page.get_by_role("button", name="Start a call with Natalie")).to_be_enabled()
    expect(page.get_by_role("log")).to_have_attribute("aria-live", "polite")
    expect(page.locator(".live-badge")).to_have_count(0)


def test_full_voice_call_happy_path(page):
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("I'm Natalie from Sam's Club")
    expect(page.locator(".live-badge")).to_have_text("● Live")
    expect(page.locator("#timer")).to_be_visible()
    expect(page.get_by_role("button", name="Pause call")).to_be_visible()

    for i, text in enumerate(["Sure", "Yes", "Yes", "done", "done", "done", "pay in full", "done"], start=2):
        wait_listening(page)
        say(page, text)
        expect(agent_bubbles(page)).to_have_count(i)
    expect(agent_bubbles(page).last).to_contain_text("within two business days")
    expect(page.locator("#transcript")).to_contain_text("get_cart")
    expect(page.locator("#transcript")).to_contain_text("place_order")
    wait_listening(page)
    say(page, "No thanks")
    expect(page.locator("#status")).to_contain_text("Call ended")
    expect(page.locator("#transcript")).to_contain_text("Demo order SC-")
    expect(page.get_by_role("button", name="Start a call with Natalie")).to_have_text("Start again")
    spoken = page.evaluate("window.__spoken.map(s => s.text).join(' ')")
    assert "open the Sam's Club app" in spoken and "Have a wonderful day" in spoken


def test_partial_transcript_shown_live(page):
    page.get_by_role("button", name="Start a call with Natalie").click()
    wait_listening(page)
    page.evaluate("window.__partial('sure I have')")
    expect(page.locator("#partial")).to_contain_text("sure I have")


def test_barge_in_stops_tts_immediately(page):
    page.evaluate("window.__ttsMs = 5000")
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#status")).to_contain_text("speaking")
    page.wait_for_function("() => window.__rec && window.__rec.running")
    page.evaluate("window.__partial('hold on please')")
    assert page.evaluate("window.__cancels") >= 1
    expect(page.locator("#transcript")).to_contain_text("Interrupted by user at 00:0")
    expect(page.locator("#status")).to_have_text("Listening…")


def test_echo_of_agent_voice_does_not_barge_in(page):
    page.evaluate("window.__ttsMs = 1500")
    page.get_by_role("button", name="Start a call with Natalie").click()
    page.wait_for_function("() => window.__spoken.some(s => s.text.includes('Natalie')) && window.__rec && window.__rec.running")
    page.evaluate("window.__partial('Natalie from')")
    page.evaluate("window.__say('Natalie from Sams Club')")
    assert page.evaluate("window.__cancels") == 0
    page.wait_for_timeout(1500)
    expect(page.locator("#transcript .bubble-user")).to_have_count(0)  # echo never becomes a user turn


def test_pause_and_resume(page):
    page.get_by_role("button", name="Start a call with Natalie").click()
    wait_listening(page)
    page.get_by_role("button", name="Pause call").click()
    expect(page.locator("#status")).to_have_text("Paused")
    page.wait_for_function("() => !window.__rec.running")
    t1 = page.locator("#timer").inner_text()
    page.wait_for_timeout(1300)
    assert page.locator("#timer").inner_text() == t1
    page.get_by_role("button", name="Resume call").click()
    page.wait_for_function("() => window.__rec && window.__rec.running")
    say(page, "Sure")
    expect(agent_bubbles(page)).to_have_count(2)


def test_mute_stops_listening_until_unmuted(page):
    mute = page.get_by_role("button", name="Mute")
    expect(mute).to_be_disabled()
    page.get_by_role("button", name="Start a call with Natalie").click()
    wait_listening(page)
    mute.click()
    expect(mute).to_have_attribute("aria-pressed", "true")
    page.wait_for_function("() => !window.__rec.running")
    expect(page.locator("#call-meta")).to_contain_text("Muted")
    page.get_by_label("Type a reply instead of speaking").fill("Sure")  # typing still works while muted
    page.get_by_role("button", name="Send").click()
    expect(agent_bubbles(page)).to_have_count(2)
    mute.click()
    expect(mute).to_have_attribute("aria-pressed", "false")
    page.wait_for_function("() => window.__rec && window.__rec.running")


def test_typed_opt_out_ends_call(page):
    page.get_by_role("button", name="Start a call with Natalie").click()
    wait_listening(page)
    page.get_by_label("Type a reply instead of speaking").fill("Please stop calling me")
    page.get_by_role("button", name="Send").click()
    expect(page.locator("#status")).to_contain_text("You won't be contacted again")


def test_keyboard_only_start_and_pause(page):
    page.locator("#call-btn").focus()
    page.keyboard.press("Enter")
    wait_listening(page)
    page.keyboard.press("Escape")
    expect(page.locator("#status")).to_have_text("Paused")


FAKE_TURN_BODY = (
    'data: {"type": "sentence", "text": "Hello from your key.", "lang": "en", "locale": "en-US"}\n\n'
    'data: {"type": "sentence", "text": "How can I help?", "lang": "en", "locale": "en-US"}\n\n'
    'data: {"type": "state", "state": {"language": "en", "ended": false, "orders": []}, "token": "t"}\n\n'
    'data: {"type": "done", "reply": "Hello from your key. How can I help?"}\n\n'
)


def _wav(ms: int = 150) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * (8 * ms))
    return buf.getvalue()


def _openai_key_page(browser, keyless_url, voice="nova"):
    ctx, page = _keyless_page(browser, keyless_url)
    page.route("**/api/agents/*/turn", lambda route: route.fulfill(status=200, content_type="text/event-stream", body=FAKE_TURN_BODY))
    page.locator("#settings-btn").click()
    dialog = page.get_by_role("dialog", name="Connectors")
    dialog.get_by_label("OpenAI API key", exact=True).fill("sk-test-browser-key")  # connecting makes it the active LLM
    tts = dialog.locator("#stage-tts")
    if voice != "browser":
        dialog.get_by_role("tab", name="TTS").click()
        tts.get_by_text("Use OpenAI").click()
        dialog.get_by_label("Agent voice").select_option(voice)
    dialog.get_by_role("button", name="Save").click()
    return ctx, page


def test_openai_voice_speaks_each_sentence_via_tts_proxy(browser, keyless_url):
    ctx, page = _openai_key_page(browser, keyless_url)
    requests = []

    def fake_tts(route):
        requests.append((route.request.headers, route.request.post_data_json))
        route.fulfill(status=200, content_type="audio/wav", body=_wav())

    page.route("**/api/tts", fake_tts)
    expect(page.locator("#settings-label")).to_have_text("OpenAI · gpt-4o-mini · Nova voice")
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("Hello from your key. How can I help?")
    wait_listening(page)
    assert [body["text"] for _, body in requests] == ["Hello from your key.", "How can I help?"]
    assert requests[0][1]["voice"] == "nova" and requests[0][0]["x-llm-key"] == "sk-test-browser-key"
    assert page.evaluate("window.__spoken.length") == 0  # natural voice used, not the browser voice
    ctx.close()


def test_openai_voice_failure_falls_back_to_browser_voice(browser, keyless_url):
    ctx, page = _openai_key_page(browser, keyless_url, voice="coral")
    page.route("**/api/tts", lambda route: route.fulfill(status=401, content_type="application/json", body='{"detail": "Voice service error (401)"}'))
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#banner")).to_contain_text("Natural voice unavailable")
    expect(agent_bubbles(page).first).to_contain_text("How can I help?")
    page.wait_for_function("() => window.__spoken.length === 2")
    ctx.close()


def test_browser_voice_choice_skips_tts_proxy(browser, keyless_url):
    ctx, page = _openai_key_page(browser, keyless_url, voice="browser")
    hits = []
    page.route("**/api/tts", lambda route: (hits.append(1), route.abort()))
    page.get_by_role("button", name="Start a call with Natalie").click()
    page.wait_for_function("() => window.__spoken.length === 2")
    assert hits == []
    ctx.close()


def _keyless_page(browser, keyless_url):
    ctx = browser.new_context(base_url=keyless_url, permissions=["microphone"])
    ctx.add_init_script(FAKE_SPEECH)
    pg = ctx.new_page()
    pg.goto("/")
    return ctx, pg


def test_slow_reply_gets_one_filler_but_greeting_does_not(browser, keyless_url):
    import time

    ctx, page = _keyless_page(browser, keyless_url)
    calls = []

    def slow_turn(route):
        calls.append(1)
        if len(calls) == 2:
            time.sleep(2)  # the LLM is slow on the user's turn
        route.fulfill(status=200, content_type="text/event-stream", body=FAKE_TURN_BODY)

    page.route("**/api/agents/*/turn", slow_turn)
    page.get_by_role("button", name="Start a call with Natalie").click()
    wait_listening(page)
    greeting = page.evaluate("window.__spoken.map(s => s.text)")
    assert greeting == ["Hello from your key.", "How can I help?"]  # no filler before the greeting
    say(page, "what is in my cart")
    page.wait_for_function("() => window.__spoken.length >= 5")
    spoken = page.evaluate("window.__spoken.map(s => s.text)")[2:]
    assert spoken[0] in ["Let me see.", "One sec.", "Hmm, let me check.", "Just a moment."]
    assert spoken[1:] == ["Hello from your key.", "How can I help?"]
    ctx.close()


def test_keyless_server_defaults_to_scripted_demo_and_browser_speech(browser, keyless_url):
    ctx, page = _keyless_page(browser, keyless_url)
    seen = {}
    page.on("request", lambda r: seen.update(r.headers) if r.url.endswith("/turn") else None)
    expect(page.locator("#settings-label")).to_have_text("Scripted demo · browser voice")
    expect(page.locator("#key-status")).to_contain_text("demo mode")
    page.get_by_role("button", name="Start a call with Natalie").click()  # nothing connected: no settings prompt
    expect(agent_bubbles(page).first).to_contain_text("I'm Natalie from Sam's Club")
    assert seen["x-llm-provider"] == "demo" and "x-llm-key" not in seen
    ctx.close()


def test_connectors_dialog_picks_one_active_provider_per_stage(browser, keyless_url):
    ctx, page = _keyless_page(browser, keyless_url)
    page.locator("#settings-btn").click()
    dialog = page.get_by_role("dialog", name="Connectors")
    llm = dialog.locator("#stage-llm")
    expect(llm.locator(".conn-card.is-active")).to_have_attribute("data-id", "demo")
    expect(llm.get_by_text("Add a key to use").first).to_be_visible()  # keyed providers are locked until connected
    dialog.get_by_role("tab", name="ASR / STT").click()
    dialog.get_by_label("Deepgram API key", exact=True).fill("dg-test-key")
    expect(dialog.get_by_label("Deepgram API key (voice)")).to_have_value("dg-test-key")  # one key, both stages
    expect(dialog.locator("#stage-stt .conn-card.is-active")).to_have_attribute("data-id", "deepgram")
    expect(dialog.locator("#stage-tts .conn-card.is-active")).to_have_attribute("data-id", "deepgram")
    dialog.get_by_role("tab", name="LLM").click()
    dialog.get_by_label("Groq API key", exact=True).fill("gsk-test")
    dialog.get_by_label("OpenAI API key", exact=True).fill("sk-test")
    expect(llm.locator(".conn-card.is-active")).to_have_attribute("data-id", "groq")  # first connected LLM stays active
    llm.get_by_text("Use OpenAI").click()
    expect(llm.locator(".conn-card.is-active")).to_have_attribute("data-id", "openai")
    dialog.get_by_role("button", name="Save").click()
    expect(page.locator("#settings-label")).to_have_text("OpenAI · gpt-4o-mini · Thalia voice · Deepgram")
    expect(page.locator("#key-status")).to_contain_text("3 connected")
    ctx.close()


def test_user_api_key_is_sent_as_headers_and_kept_in_browser_only(browser, keyless_url):
    ctx, page = _keyless_page(browser, keyless_url)
    seen = {}

    def fake_turn(route):
        seen.update(route.request.headers)
        route.fulfill(
            status=200,
            content_type="text/event-stream",
            body=FAKE_TURN_BODY,
        )

    page.route("**/api/agents/*/turn", fake_turn)
    page.route("**/api/tts", lambda route: route.fulfill(status=200, content_type="audio/wav", body=_wav()))
    page.locator("#settings-btn").click()
    dialog = page.get_by_role("dialog", name="Connectors")
    dialog.get_by_label("OpenAI API key", exact=True).fill("sk-test-browser-key")
    dialog.get_by_role("textbox", name="Model (optional)").fill("gpt-4o-mini")
    dialog.get_by_role("button", name="Save").click()
    expect(page.locator("#settings-label")).to_have_text("OpenAI · gpt-4o-mini · browser voice")
    assert page.evaluate("() => localStorage.getItem('llmSettings') || localStorage.getItem('connectorKeys')") is None  # not remembered by default
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("Hello from your key.")
    assert seen["x-llm-key"] == "sk-test-browser-key"
    assert seen["x-llm-provider"] == "openai" and seen["x-llm-model"] == "gpt-4o-mini"
    ctx.close()


def test_turn_pipeline_shows_stage_timings(page):
    page.get_by_role("button", name="Start a call with Natalie").click()
    rows = page.locator("#pipeline-list > li")
    expect(rows).to_have_count(1)
    expect(rows.first).to_contain_text("Call connected (greeting)")
    wait_listening(page)
    say(page, "Sure")
    expect(rows).to_have_count(2)
    newest = rows.first
    expect(newest).to_contain_text("Turn 2")
    expect(newest).to_contain_text("First audio")
    expect(newest).to_contain_text("Turn duration")
    expect(newest.locator(".seg-asr")).to_have_count(1)
    expect(newest.locator(".seg-endpoint")).to_have_count(1)
    expect(newest.locator(".seg-tool")).to_have_count(1)  # get_cart
    expect(newest.locator(".seg-tts")).to_have_count(1)
    expect(newest.locator("code")).to_have_text(re.compile(r"-t2$"))
    expect(page.locator("#pipeline-summary")).to_contain_text("Average first audio")


# ---------- Streaming speech (Deepgram STT + ElevenLabs TTS), vendors mocked at the WebSocket level ----------

EL_VOICE = "cgSgspJ2msm6clMCkdW9"
SPEECH_SETUP = (
    "localStorage.setItem('speechSettings', JSON.stringify({stt: 'deepgram', deepgramKey: 'dg-test-key', elevenKey: 'el-test-key'}));"
    f"localStorage.setItem('ttsVoice', 'el:{EL_VOICE}');"
)


def _pcm_b64(ms: int) -> str:
    import base64
    import math

    return base64.b64encode(b"".join(int(3000 * math.sin(i / 6)).to_bytes(2, "little", signed=True) for i in range(24 * ms))).decode()


class FakeVendors:
    """Deepgram and ElevenLabs WebSocket servers, as seen by the page."""

    def __init__(self, ctx, audio_ms: int = 200):
        import json as _json

        self.json = _json
        self.audio_ms = audio_ms
        self.el_fail: str | None = None
        self.dg, self.dg_urls, self.audio_bytes = [], [], 0
        self.el_texts, self.el_init = [], []
        self.speak_urls, self.speak_texts = [], []
        ctx.route_web_socket(re.compile(r"wss://api\.deepgram\.com/.*"), self._deepgram)
        ctx.route_web_socket(re.compile(r"wss://api\.elevenlabs\.io/.*"), self._eleven)

    def _deepgram(self, ws):
        if "/v1/speak" in ws.url:
            return self._speak(ws)
        self.dg.append(ws)
        self.dg_urls.append(ws.url)

        def on(m):
            if isinstance(m, bytes):
                self.audio_bytes += len(m)

        ws.on_message(on)

    def _speak(self, ws):
        self.speak_urls.append(ws.url)

        def on(m):
            d = self.json.loads(m)
            if d.get("type") == "Speak":
                self.speak_texts.append(d["text"])
            elif d.get("type") == "Flush":
                import base64

                ws.send(base64.b64decode(_pcm_b64(self.audio_ms)))
                ws.send(self.json.dumps({"type": "Flushed", "sequence_id": 0}))

        ws.on_message(on)

    def _eleven(self, ws):
        def on(m):
            d = self.json.loads(m)
            if "xi_api_key" in d:
                self.el_init.append(d)
            elif d.get("text", "").strip():
                self.el_texts.append(d["text"].strip())
                if self.el_fail:
                    ws.close(code=1008, reason=self.el_fail)
                    return
                ws.send(self.json.dumps({"audio": _pcm_b64(self.audio_ms)}))
                ws.send(self.json.dumps({"isFinal": True}))

        ws.on_message(on)

    def say(self, text: str, final: bool = True):
        msg = lambda is_final: self.json.dumps(  # noqa: E731
            {"type": "Results", "is_final": is_final, "speech_final": is_final, "channel": {"alternatives": [{"transcript": text}]}}
        )
        self.dg[-1].send(msg(False))
        if final:
            self.dg[-1].send(msg(True))


@pytest.fixture(scope="module")
def quiet_browser(pw, tmp_path_factory):
    """Fake mic plays silence (the default fake device beeps, which the VAD would rightly treat as voice)."""
    wav = tmp_path_factory.mktemp("audio") / "silence.wav"
    wav.write_bytes(_wav(1000))
    channel = os.environ.get("PW_CHANNEL", "chrome")
    b = pw.chromium.launch(
        channel=None if channel == "chromium" else channel,
        args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required",
        ],
    )
    yield b
    b.close()


def _stream_page(quiet_browser, base_url, audio_ms=200, setup=SPEECH_SETUP):
    ctx = quiet_browser.new_context(base_url=base_url, permissions=["microphone"])
    ctx.add_init_script(FAKE_SPEECH)
    ctx.add_init_script(setup)
    vendors = FakeVendors(ctx, audio_ms)
    page = ctx.new_page()
    page.goto("/?debug")
    return ctx, page, vendors


def _wait(page, cond, timeout_ms=5000):
    for _ in range(timeout_ms // 50):
        if cond():
            return
        page.wait_for_timeout(50)
    raise AssertionError("condition not met")


def test_streaming_call_uses_deepgram_and_elevenlabs(quiet_browser, base_url):
    ctx, page, vendors = _stream_page(quiet_browser, base_url)
    expect(page.locator("#settings-label")).to_contain_text("Jessica voice · Deepgram")
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("Natalie")
    wait_listening(page)
    assert vendors.el_init[0]["xi_api_key"] == "el-test-key"
    assert page.evaluate("window.__spoken.length") == 0  # ElevenLabs spoke, not the browser voice
    assert page.evaluate("window.__recs.length") == 0  # Deepgram listened, not the browser recognizer
    url = vendors.dg_urls[0]
    assert "model=nova-3" in url and "endpointing=450" in url and "interim_results=true" in url
    _wait(page, lambda: vendors.audio_bytes > 3000)  # mic PCM is streaming

    vendors.say("Sure")
    # speech_final ends the turn right away (no browser-side silence timer)
    expect(page.locator("#transcript .bubble-user").last).to_contain_text("Sure", timeout=1000)
    expect(agent_bubbles(page)).to_have_count(2)
    html = page.content()
    assert "ASR (Deepgram)" in html and "TTS (ElevenLabs)" in html
    ctx.close()


def test_streaming_barge_in_is_recorded_in_history(quiet_browser, base_url):
    ctx, page, vendors = _stream_page(quiet_browser, base_url, audio_ms=4000)
    bodies = []

    def record(route):
        bodies.append(route.request.post_data_json)
        route.continue_()

    page.route("**/api/agents/*/turn", record)
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("Natalie")  # audio is playing
    vendors.say("Natalie", final=False)  # one word the agent just said: still the user (echo-cancelled audio)
    expect(page.locator("#transcript")).to_contain_text("Interrupted by user at 00:0")
    vendors.say("Natalie hold on")
    _wait(page, lambda: len(bodies) == 2)
    assistant = bodies[1]["history"][-1]
    assert assistant["role"] == "assistant"
    assert re.search(r"^Hi! … \[interrupted by user at 00:0\d\]$", assistant["content"])
    assert bodies[1]["user_text"] == "Natalie hold on"
    ctx.close()


def test_backchannel_over_the_agent_does_not_interrupt_and_answers_her_question(quiet_browser, base_url):
    ctx, page, vendors = _stream_page(quiet_browser, base_url, audio_ms=1500)
    bodies = []

    def record(route):
        bodies.append(route.request.post_data_json)
        route.continue_()

    page.route("**/api/agents/*/turn", record)
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#status")).to_contain_text("speaking")
    vendors.say("Okay", final=False)
    vendors.say("Okay")
    page.wait_for_timeout(300)
    assert "Interrupted by user" not in page.locator("#transcript").inner_text()
    expect(page.locator("#status")).to_contain_text("speaking")
    # The greeting ends with a question, so the "okay" answers it once she's done.
    _wait(page, lambda: len(bodies) == 2, timeout_ms=10000)
    assert bodies[1]["user_text"] == "Okay"
    assert "interrupted" not in bodies[1]["history"][-1]["content"]
    ctx.close()


def test_vad_false_interruption_resumes_agent(quiet_browser, base_url):
    ctx, page, vendors = _stream_page(quiet_browser, base_url, audio_ms=1200)
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#status")).to_contain_text("speaking")
    sent = len(vendors.el_texts)
    page.evaluate("window.__session._onVadSpeech()")  # a cough: VAD fires, but no words follow
    expect(page.locator("#status")).to_have_text("Listening…")
    expect(page.locator("#status")).to_contain_text("speaking", timeout=3000)  # resumed
    assert len(vendors.el_texts) > sent  # the cut-off sentence is spoken again
    expect(page.locator("#transcript")).not_to_contain_text("Interrupted")
    first = agent_bubbles(page).first.inner_text()
    assert first.count("Natalie") == 1  # the resumed sentence isn't duplicated in the transcript
    ctx.close()


def test_elevenlabs_failure_falls_back_to_browser_voice(quiet_browser, base_url):
    ctx, page, vendors = _stream_page(quiet_browser, base_url)
    vendors.el_fail = "Invalid API key"
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#banner")).to_contain_text("Natural voice unavailable (Invalid API key)")
    page.wait_for_function("() => window.__spoken.length >= 1")
    ctx.close()


def test_vad_fires_on_sustained_voice_not_echo_or_short_noise(page):
    result = page.evaluate(
        """async () => {
          const { VoiceActivityDetector } = await import('/js/vad.js');
          let amp = 0, playing = false, fired = 0, t = 0;
          const analyser = { fftSize: 64, getFloatTimeDomainData(a) { for (let i = 0; i < a.length; i++) a[i] = (i % 2 ? 1 : -1) * amp; } };
          const v = new VoiceActivityDetector({ getAnalyser: () => analyser, isAgentPlaying: () => playing, onSpeech: () => fired++, now: () => t });
          const run = (ms, a, p) => { amp = a; playing = p; for (let i = 0; i < ms / 20; i++) { t += 20; v._tick(); } return fired; };
          return [
            run(500, 0.3, false),  // user talking while the agent is silent: not a barge-in
            run(1000, 0.04, true), // residual echo of the agent's voice
            run(100, 0.3, true),   // short noise
            run(200, 0.01, true),
            run(300, 0.3, true),   // sustained voice over the agent
            run(500, 0.3, true),   // same utterance: fires once
          ];
        }"""
    )
    assert result == [0, 0, 0, 0, 1, 1]


def test_vad_ignores_fan_and_claps_but_hears_voice_quickly(page):
    result = page.evaluate(
        """async () => {
          const { VoiceActivityDetector } = await import('/js/vad.js');
          const SR = 48000, N = 2048;
          let src = () => 0, t = 0, fired = 0, firedAt = null, n0 = 0;
          let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
          const fan = () => rnd() * 0.06;                                  // steady broadband noise, rms ~0.035
          const voice = (i) => {                                            // 140 Hz voice, harmonics, 4 Hz syllables
            const ts = i / SR, env = 0.35 + 0.65 * Math.abs(Math.sin(2 * Math.PI * 4 * ts));
            let v = 0; for (let h = 1; h <= 6; h++) v += Math.sin(2 * Math.PI * 140 * h * ts) / h;
            return 0.12 * env * v + fan();
          };
          const analyser = { fftSize: N, context: { sampleRate: SR },
            getFloatTimeDomainData(a) { for (let i = 0; i < N; i++) a[i] = src(n0 + i); } };
          const v = new VoiceActivityDetector({ getAnalyser: () => analyser, isAgentPlaying: () => true,
            onSpeech: () => { fired++; firedAt ??= t; }, now: () => t });
          let cpu = 0, frames = 0;
          const run = (ms, f) => { src = f; for (let i = 0; i < ms / 20; i++) { t += 20; n0 += SR / 50;
            const c = performance.now(); v._tick(); cpu += performance.now() - c; frames++; } return fired; };
          run(300, () => 0.004 * rnd());               // quiet room, echo learning
          const fanOnly = run(3000, fan);              // fan switches on and keeps running
          const clap = run(120, () => rnd() * 0.6) + run(300, fan); // a clap / door bang
          const start = t;
          const spoke = run(600, voice);               // user talks over the agent, fan still on
          return { fanOnly, clap, spoke, latency: firedAt - start, cpuMs: cpu / frames };
        }"""
    )
    assert result["fanOnly"] == 0 and result["clap"] == 0
    assert result["spoke"] == 1
    assert result["latency"] <= 240  # same ~200 ms barge-in as before (plus one frame)
    assert result["cpuMs"] < 1.0


def test_vad_ignores_agents_own_echo_over_a_fan_but_hears_the_user(page):
    """The agent's echo leaking past the echo canceller is a pitched human voice that gets louder after a quiet
    onset; judged against the live speaker level it must not interrupt her, while the user still can."""
    result = page.evaluate(
        """async () => {
          const { VoiceActivityDetector } = await import('/js/vad.js');
          const SR = 48000, N = 2048, HOP = SR / 50;
          let seed = 11; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
          const tone = (f, ts) => { let v = 0; for (let h = 1; h <= 6; h++) v += Math.sin(2 * Math.PI * f * h * ts) / h; return v; };
          // Natalie: 210 Hz voice, 3 Hz syllables; TTS starts with a soft breath, then full voice at 0.4 s.
          const natalie = (i) => { const ts = i / SR; const ramp = ts < 0.4 ? 0.1 : 1;
            return 0.25 * ramp * (0.3 + 0.7 * Math.abs(Math.sin(2 * Math.PI * 3 * ts))) * tone(210, ts); };
          const user = (i) => { const ts = i / SR; return 0.12 * (0.35 + 0.65 * Math.abs(Math.sin(2 * Math.PI * 4 * ts))) * tone(120, ts); };
          const delay = Math.round(0.06 * SR);
          // Imperfect echo canceller: residual ~12% of the output, wobbling 2x, plus a quiet fan.
          const echo = (i) => (0.08 + 0.08 * Math.abs(Math.sin(i / SR * 1.7))) * natalie(i - delay);
          const fan = () => rnd() * 0.012;
          const make = (withRef, userFrom) => {
            let t = 0, n0 = 0, fired = 0, firedAt = null;
            const mic = { fftSize: N, context: { sampleRate: SR }, getFloatTimeDomainData(a) {
              for (let k = 0; k < N; k++) { const i = n0 + k; a[k] = echo(i) + fan() + (i >= userFrom ? user(i) : 0); } } };
            const spkLevel = () => { let s = 0; for (let k = 0; k < 512; k++) { const x = natalie(n0 + N - 512 + k); s += x * x; } return Math.sqrt(s / 512); };
            const v = new VoiceActivityDetector({ getAnalyser: () => mic, isAgentPlaying: () => true,
              getSpeakerLevel: withRef ? spkLevel : null, onSpeech: () => { fired++; firedAt ??= t; }, now: () => t });
            return (ms) => { for (let k = 0; k < ms / 20; k++) { t += 20; n0 += HOP; v._tick(); } return { fired, firedAt }; };
          };
          const never = 1e12, userAt = 6000;
          return {
            oldEcho: make(false, never)(6000).fired,       // reproduces the bug: Natalie interrupts herself
            newEcho: make(true, never)(6000).fired,
            barge: make(true, userAt / 1000 * SR)(6600),   // user talks over her at 6.0 s
            userAt,
          };
        }"""
    )
    assert result["oldEcho"] > 0  # the fixed-level echo estimate is fooled
    assert result["newEcho"] == 0
    assert result["barge"]["fired"] == 1
    assert result["barge"]["firedAt"] - result["userAt"] <= 240


SILERO_JS = """async (b64) => {
  const { loadSilero, SileroModel } = await import('/js/silero.js');
  const m = new SileroModel(await loadSilero());
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0)); const dv = new DataView(bytes.buffer);
  let off = 12; while (String.fromCharCode(...bytes.slice(off, off + 4)) !== 'data') off += 8 + dv.getUint32(off + 4, true);
  const n = dv.getUint32(off + 4, true) / 2, speech = new Float32Array(n);
  for (let i = 0; i < n; i++) speech[i] = dv.getInt16(off + 8 + i * 2, true) / 32768;
  const SR = 16000; let seed = 3, lp = 0; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  // A fast fan: low-passed whoosh modulated at the blade-pass rate plus a 100 Hz motor hum (looks "pitched").
  const fan = (i, g) => { const ts = i / SR; lp += 0.15 * (rnd() - lp);
    let hum = 0; for (let h = 1; h <= 4; h++) hum += Math.sin(2 * Math.PI * 100 * h * ts) / h;
    return g * (2.2 * lp * (1 + 0.6 * Math.sin(2 * Math.PI * 6 * ts)) + 0.25 * hum); };
  const run = async (len, f) => { m.reset(); const ps = []; let ms = 0;
    for (let s = 0; s + 512 <= len; s += 512) { const fr = new Float32Array(512); for (let k = 0; k < 512; k++) fr[k] = f(s + k);
      const c = performance.now(); ps.push(await m.score(fr)); ms += performance.now() - c; }
    return { max: Math.max(...ps), share: ps.filter(p => p >= 0.5).length / ps.length, ms: ms / ps.length }; };
  return { fan: await run(SR * 5, i => fan(i, 0.1)), loudFan: await run(SR * 5, i => fan(i, 0.3)),
           speechOverFan: await run(n, i => speech[i] + fan(i, 0.1)) };
}"""


def test_silero_scores_speech_high_and_a_fast_fan_low(page):
    import base64
    from pathlib import Path

    wav = base64.b64encode((Path(__file__).parent / "fixtures" / "speech_16k.wav").read_bytes()).decode()
    r = page.evaluate(SILERO_JS, wav)
    assert r["fan"]["max"] < 0.5 and r["loudFan"]["max"] < 0.5  # never speech, even 3x louder
    assert r["speechOverFan"]["share"] > 0.6                       # real speech (macOS `say`) over the fan
    assert r["fan"]["ms"] < 5                                      # ~0.2 ms per 32 ms frame: no added latency


def test_vad_trusts_the_speech_model_over_a_pitched_fan_hum(page):
    """A motor hum is periodic, so the rule-based pitch check would accept it; the speech model rejects it."""
    result = page.evaluate(
        """async () => {
          const { VoiceActivityDetector } = await import('/js/vad.js');
          const SR = 48000, N = 2048;
          let t = 0, n0 = 0, fired = 0, firedAt = null, prob = 0.05, src = () => 0;
          const hum = (i) => { let v = 0; for (let h = 1; h <= 4; h++) v += Math.sin(2 * Math.PI * 100 * h * i / SR) / h;
            return v * (0.04 + 0.03 * Math.sin(2 * Math.PI * 6 * i / SR)); };     // whooshing 100 Hz hum
          const voice = (i) => { let v = 0; for (let h = 1; h <= 6; h++) v += Math.sin(2 * Math.PI * 140 * h * i / SR) / h; return 0.12 * v + hum(i); };
          const analyser = { fftSize: N, context: { sampleRate: SR }, getFloatTimeDomainData(a) { for (let k = 0; k < N; k++) a[k] = src(n0 + k); } };
          const model = { start() {}, stop() {}, get probability() { return prob; } };
          const v = new VoiceActivityDetector({ getAnalyser: () => analyser, isAgentPlaying: () => true, speechModel: model,
            onSpeech: () => { fired++; firedAt ??= t; }, now: () => t });
          const run = (ms, f, p) => { src = f; prob = p; for (let k = 0; k < ms / 20; k++) { t += 20; n0 += SR / 50; v._tick(); } return fired; };
          run(300, () => 0, 0.01);
          const fan = run(3000, hum, 0.05);
          const start = t;
          const spoke = run(600, voice, 0.95);
          const noModel = new VoiceActivityDetector({ getAnalyser: () => analyser, isAgentPlaying: () => true,
            speechModel: { start() {}, stop() {}, probability: null }, onSpeech: () => {}, now: () => t });
          for (let k = 0; k < 25; k++) { src = k < 20 ? () => 0 : voice; t += 20; n0 += SR / 50; noModel._tick(); }
          return { fan, spoke, latency: firedAt - start, fallbackRuns: noModel._run > 0 };
        }"""
    )
    assert result["fan"] == 0
    assert result["spoke"] == 1 and result["latency"] <= 240
    assert result["fallbackRuns"]  # model not loaded yet: the rule-based check still works


def test_call_runs_the_speech_model_on_the_live_mic(quiet_browser, base_url):
    ctx, page, _ = _stream_page(quiet_browser, base_url)
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(page.locator("#status")).to_contain_text("speaking")
    page.wait_for_function("() => typeof window.__session.vad.speechModel.probability === 'number'", timeout=10000)
    assert page.evaluate("window.__session.vad.speechModel.probability") < 0.5  # silent fake mic
    ctx.close()


def test_deepgram_aura_voice_needs_only_the_deepgram_key(quiet_browser, base_url):
    setup = (
        "localStorage.setItem('speechSettings', JSON.stringify({stt: 'deepgram', deepgramKey: 'dg-test-key', elevenKey: ''}));"
        "localStorage.setItem('ttsVoice', 'dg:aura-2-thalia-en');"
    )
    ctx, page, vendors = _stream_page(quiet_browser, base_url, setup=setup)
    expect(page.locator("#settings-label")).to_contain_text("Thalia voice · Deepgram")
    page.get_by_role("button", name="Start a call with Natalie").click()
    expect(agent_bubbles(page).first).to_contain_text("Natalie")
    wait_listening(page)
    assert "model=aura-2-thalia-en" in vendors.speak_urls[0] and "encoding=linear16" in vendors.speak_urls[0]
    assert any("Natalie" in t for t in vendors.speak_texts)
    assert page.evaluate("window.__spoken.length") == 0  # Aura spoke, not the browser voice
    assert "TTS (Deepgram)" in page.content()
    ctx.close()

