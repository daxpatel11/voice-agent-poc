# Sam's Club Voice Agents POC

A browser voice agent demo with **fake data**, for illustration only (not an official Sam's Club product). Press **Start Speaking** and talk to *Natalie*:

- **Cart Recovery Nudge**: Natalie calls about the Samsung 65-inch TV left in your cart. She offers $50 instant savings plus free shipping and walks you through app → cart → Check out → pay in full or monthly. Then she confirms delivery.

You can interrupt her (barge-in) or pause the call. With an OpenAI key she speaks with a natural OpenAI voice; otherwise she uses the free browser voice.

```
┌ Header: Sam's Club • Voice AI Sandbox · Connected · API Configuration (keys n/3) ─────────────────┐
┌ Agent & phone ─────┐┌ Voice interaction hub ────────┐┌ Live transcript & tool execution ─┐
│ Active agent card  ││ orb + wave lines (mic/speaker) ││ agent / user bubbles               │
│ Cart Recovery ● Live││ End call · Start/Pause · timer ││ 🔧 tool: get_cart → result chips   │
│ (more agents: YAML)││ telemetry: first audio, turn # ││ tool chips; switch = raw tool logs │
│ Phone (coming soon)││ Mute · Call settings           ││ type a reply                       │
└────────────────────┘└────────────────────────────────┘└────────────────────────────────────┘
┌ Real-time pipeline telemetry: one bar per turn on a shared seconds axis ──────────────────────┐
```

**Mute** stops listening (speech recognition and barge-in detection) while Natalie keeps talking; typing still works. The phone card is a placeholder until a telephony provider is added.

## Architecture

```
Browser (holds transcript + signed call state)              Server (stateless FastAPI)
─────────────────────────────────────────────               ──────────────────────────────────────
SpeechProvider: Web Speech STT ──user_text──►  POST /api/agents/{id}/turn {history, state, user_text}
                                                  │ verify HMAC state → guardrails (opt-out, redact card data)
                                                  │ LLMProvider (OpenAI-compatible, streamed, tool calls)
                                                  │   tools: search_products / add_item_to_cart / modify_cart /
                                                  │          get_recommendations / get_cart / get_offer / place_order
SpeechProvider TTS ◄── SSE ────────────────────    ▼ sentence, sentence, …, tool, state{token}, done
 browser speechSynthesis (free)  or
 OpenAI voice ◄── POST /api/tts {text, voice} (one sentence at a time, prefetched; stops on barge-in)
```

| Concern | Implementation | Swap later for |
|---|---|---|
| LLM | `voice_agent/llm.py` `OpenAICompatibleProvider` (env-configured) | Any OpenAI-compatible API: OpenAI, Groq, Gemini, Azure, a gateway |
| Speech-to-text | `public/js/speech.js` `WebSpeechSTT` (free) | Whisper / Deepgram STT behind the same interface |
| Text-to-speech | `BrowserTTS` (free) or `OpenAITTS` → `/api/tts` (`gpt-4o-mini-tts`) | ElevenLabs etc. behind the same interface |
| Data | `voice_agent/repository.py` `JsonRepository` over `data/*.json` (read-only) | Postgres / Cosmos implementing the `Repository` protocol |
| Writes | The working cart and `place_order`'s fake order id live in the signed call state | Real order API |
| Call state | HMAC-signed token round-tripped by the browser (`voice_agent/state.py`) | Server-side session store if needed |

The server stores nothing between turns. Each turn re-sends the history and a signed state token, so any instance can serve any turn. This works on serverless platforms and keeps the backend free of WebSockets.

**Prompt layout (for provider prompt caching).** Providers cache an identical request prefix, so each request is ordered from most to least stable: tools → system prompt (built only from the agent YAML; identical every turn) → history (append-only) → last user message. Everything that changes per turn goes in that last message as a `[CALL CONTEXT]` block (current language, cart/offer/orders fetched so far, notes for this turn) followed by `[CUSTOMER SAID] <text>`. This turn's tool calls and results are appended after it. See `voice_agent/prompt.py`.

### Layout

```
api/index.py                 Vercel / ASGI entrypoint (app = create_app())
voice_agent/
  app.py                     routes + SSE
  turn.py                    turn orchestration: guardrails → LLM ↔ tools loop → sentence stream
  llm.py                     LLMProvider + OpenAI-compatible streaming client
  demo_llm.py                scripted offline LLM (LLM_PROVIDER=fake) for tests / key-less demos
  prompt.py, tools.py, repository.py, state.py, text.py, agents.py, config.py
  tts.py                     optional OpenAI voice proxy (/api/tts)
  agents/*.yaml              one file per agent (cart_recovery)
data/*.json                  fake carts / offers / delivery estimates / catalog
public/                      static UI (index.html, styles.css, js/{app,voice,speech,orb,api}.js)
tests/                       unit, API conversation, live (real LLM), Playwright e2e
scripts/smoke.sh             curl smoke test against any deployment
```

## Run locally

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Use **Chrome or Edge** (Web Speech API), and preferably **headphones** so the mic doesn't pick up the agent's voice.

```bash
cp .env.example .env            # set LLM_API_KEY and STATE_SECRET
uv sync
uv run uvicorn api.index:app --reload --port 8000
open http://localhost:8000      # localhost counts as a secure context, so the mic works over http
```

To run without an API key, use the deterministic scripted agent:

```bash
LLM_PROVIDER=fake uv run uvicorn api.index:app --port 8000
```

### Environment variables

| Var | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` (any OpenAI-compatible API) or `fake` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | e.g. Groq `https://api.groq.com/openai/v1`, Gemini `https://generativelanguage.googleapis.com/v1beta/openai` |
| `LLM_API_KEY` | – | Optional server key (**secret**). If empty, users enter their own key in the browser |
| `LLM_MODEL` | `gpt-4o-mini` | Must support tool calling |
| `LLM_AUTH_HEADER` / `LLM_AUTH_SCHEME` | `Authorization` / `Bearer` | For gateways using `X-Api-Key`, set the scheme to empty |
| `LLM_TIMEOUT_SECONDS` | `30` | |
| `STATE_SECRET` | random per process | **Required in production.** It must be the same on every instance |
| `DEMO_ACCESS_CODE` | empty | If set, the UI asks for it and the API rejects turns without it. This protects your key on a public URL |

## Turn pipeline (latency view)

The **pipeline telemetry** panel under the call shows one bar per turn (newest first), all on a shared seconds axis, built from real measurements. Each bar contains these stages:

| Stage | What's measured | Where |
|---|---|---|
| Mic · ASR | first partial → last final result (streams while you speak), then the endpoint silence wait (900 ms) | browser |
| LLM · tools | each LLM round (white tick = first token) and each tool call | server `metrics` SSE event |
| TTS | first audio → last audio (or barge-in); drawn on the lower part of the bar so the LLM's streaming tail stays visible above it | browser |

- **First audio** is the time from your last recognized word to Natalie's first audio. With the OpenAI voice this includes the `/api/tts` request for the first sentence; later sentences are prefetched while earlier ones play.

Each row shows its trace ID (`<call_id>-t<n>`). The server logs the same ID with the spans as a JSON `turn` log line, so you can match a row to the Vercel or container logs.

The **Scripted demo** provider streams at a realistic LLM pace (~350 ms first token) so the timeline is meaningful without a key.

## Bring your own API key (in the browser)

Click **Connectors** (top right) or **Call settings**. The dialog has a tab per pipeline stage (ASR / STT, LLM, TTS), each listing its provider cards:

| Stage | Free default (no key) | Connectors |
|---|---|---|
| ASR / STT | Browser (Web Speech API) | Deepgram Nova-3 |
| LLM | Scripted demo | OpenAI, Groq, Google Gemini, Sarvam AI |
| TTS | Browser voice | Deepgram Aura-2, ElevenLabs, OpenAI |

Paste a key on a card to connect that vendor. One key serves every stage the vendor appears in (Deepgram = STT + TTS, OpenAI = LLM + TTS). A newly connected vendor becomes **Active** for any stage that was still on the free default. Click **Use …** on another card to switch. The model field sits inside the active LLM card and the voice picker inside the active TTS card. **With nothing connected, calls just work** on the scripted demo plus browser speech.

- The key is kept in browser storage only. It uses `sessionStorage` by default; tick "Remember" for `localStorage`.
- Each turn sends the key as the `X-LLM-Key` header. The server uses it for that one request and never stores it; log lines mask anything key-shaped.
- The browser picks a provider **id**, never a URL. Base URLs are fixed server-side in `voice_agent/providers.py`, so the server can't be used as an open proxy.
- Users with their own key, or on the scripted demo, don't need `DEMO_ACCESS_CODE`, which only protects the server's key.
- A server key (`LLM_API_KEY`) is optional. Without one, every user must bring a key or use the scripted demo.

### Agent voice

The same dialog has an **Agent voice** picker: **Browser voice (free)** or an OpenAI voice (Nova is the default; Shimmer, Coral, Sage and others are also available). OpenAI voices are used when you've entered an OpenAI key, or when the server's own key is an OpenAI key. Otherwise the browser voice is used.

- The browser posts each sentence to `POST /api/tts {text, voice}`. The server calls OpenAI `gpt-4o-mini-tts` with warm-retail voice instructions and streams the mp3 back.
- Text is capped at 600 characters and voices come from an allowlist. The server key is protected by `DEMO_ACCESS_CODE`, like turns are.
- If TTS fails (bad key, quota, network), the call continues with the browser voice and shows a one-time notice.
- Cost is about $0.015 per minute of speech (OpenAI pricing at the time of writing).

The key does pass through this app's server on its way to the provider, so only use deployments you trust. Sending it straight from the browser to the provider would skip the server, but it would move the agent logic and tools into the browser.

## Streaming speech (Deepgram + ElevenLabs, low latency)

Open **Connectors** and paste a Deepgram key (speech-to-text: Nova-3) and an ElevenLabs key (voice: Flash v2.5). Then click **Use ElevenLabs** in the TTS row and pick a voice in that card (Jessica is the default). Keys stay in the browser, which connects straight to each vendor over WebSocket.

- **STT:** Deepgram live streaming with interim results; end of turn comes from `speech_final`/`UtteranceEnd`, with `endpointing=450`.
- **TTS:** Deepgram Aura-2 (same Deepgram key; Thalia is the default) or ElevenLabs. Either way it's a WebSocket per sentence, PCM played through Web Audio. The next sentence is prefetched.
- **Barge-in:** a local VAD on the echo-cancelled mic stops the agent within about 200 ms. Speech vs noise is decided by [Silero VAD](https://github.com/snakers4/silero-vad) v5 (MIT, 2 MB) running in the browser on onnxruntime-web (MIT, WASM, ~0.2 ms per 32 ms frame), so fans, AC, traffic, typing and claps don't interrupt her. Both are vendored in `public/vendor/` (no CDN at runtime) and preloaded while the page is idle; until the model loads, a rule-based check (noise floor + voice pitch) is used. Echo is judged against the live speaker level (ElevenLabs/Deepgram voices), so Natalie's own voice leaking through the echo canceller can't interrupt her. A TV or nearby people talking still count as voice. If no words follow within 1.5 s, it was a false interruption and the agent resumes.
- **Interruptions are recorded:** the transcript shows `✋ Interrupted by user at mm:ss`, and the agent's turn in history becomes `<what was actually spoken> … [interrupted by user at mm:ss]`, so the LLM knows where it was cut off.
- **Hold phrases (server):** while a tool runs, a tool-specific phrase is spoken ("Let me pull up your cart.", "Okay, placing that now."). Each tool has several, and none repeats within a call. They are recorded in the history, so the LLM knows they were said.
- **Slow-reply filler (browser):** if nothing has been spoken 1.2 s after the user stops, the agent says "Let me see." / "One sec." This never happens on the greeting, at most once per turn and never on back-to-back turns, and it doesn't count toward "first audio" in the pipeline.
- **Fallbacks:** if Deepgram fails, the app uses browser speech recognition; if ElevenLabs fails, it uses the browser voice. A banner says so.
- **Shared demos:** browser-held vendor keys suit a personal POC only. For a shared demo, mint short-lived tokens on the server.

## Phone calls (Twilio)

The same agent works on a real phone line. The whole call loop runs on the server, so no browser is involved:

```
Phone ⇄ Twilio ⇄ WS /api/phone/media (μ-law 8 kHz) ⇄ Deepgram Nova-3 STT → run_turn() → Deepgram Aura-2 TTS (μ-law 8 kHz)
```

- **Inbound:** point the Twilio number's *A call comes in* webhook to `POST {PUBLIC_BASE_URL}/api/phone/voice`.
- **Outbound:** the UI's *Call my phone* calls `POST /api/phone/call`. It only dials numbers in `PHONE_ALLOWED_NUMBERS`.
- **Your own Twilio (Connectors → Telephony):** a visitor can paste their own Twilio Account SID, Auth Token and number in the browser. *Call my phone* then dials from their account, using their Deepgram key for speech and their active LLM. This mode is outbound only, and the server needs nothing but `PUBLIC_BASE_URL`. The keys are sent only with that request. The server holds them in memory for that one call, at most 5 minutes until answer, and drops them when the media stream starts. They are never logged or stored. This needs a single server instance, because the pending-call registry lives in memory.
- **Barge-in:** speaking two or more words, or any finalized phrase, over the agent sends Twilio `clear` and cancels the turn. Twilio `mark` acknowledgements record what the caller actually heard. Backchannels ("okay", "yeah") don't interrupt.
- **Hang-up:** after `end_call` or an opt-out, the server closes the stream once the goodbye has played, and Twilio ends the call.
- **Security:** the webhook verifies `X-Twilio-Signature`. The media WebSocket only accepts streams started by that webhook, using a short-lived HMAC token bound to the CallSid. Logs mask phone numbers to their last 4 digits.

Run it locally:

```bash
cp .env.example .env    # fill TWILIO_*, DEEPGRAM_API_KEY, LLM_API_KEY, PHONE_ALLOWED_NUMBERS, STATE_SECRET
ngrok http 8000         # or any HTTPS tunnel you're allowed to use; copy the URL into PUBLIC_BASE_URL
uv run uvicorn api.index:app --port 8000
# Twilio Console → Phone Numbers → your number → Voice → A call comes in: Webhook, POST {PUBLIC_BASE_URL}/api/phone/voice
```

Notes:

- **Trial accounts:** calls start with Twilio's trial message, and outbound calls only reach verified numbers.
- **India:** calling a +91 number needs India enabled under Voice → Settings → Geo permissions.
- **Hosting:** Vercel can't host the media WebSocket. Use Render (see Deploy) or any container host.

## Add an agent

Add a file `voice_agent/agents/<name>.yaml` (copy `cart_recovery.yaml`). It defines the persona, goal, ordered `steps`, allowed `tools`, `guardrails`, `languages` and `sample_transcript`. It shows up in the left panel automatically.

To add a new tool:
1. Implement it in `voice_agent/tools.py`.
2. Register it in the tool registry.
3. List it under the agent's `tools:`.

Unknown tool names fail at startup.

## Guardrails

- **Opt-out** ("stop calling", "opt out", "don't call me again"…) is handled deterministically before the LLM. The call ends politely.
- **No pressure**: if the member declines, wants to order on their own, or says later, Natalie stops the walkthrough, cheers them on with one quick tip ("once you're in the app, hit the cart and check out to lock in that offer"), checks if they need anything else, then thanks them and ends the call (`end_call` reason `self_serve` / `not_now`). At most one gentle reminder of the benefit, and no invented urgency or deadlines.
- **Tone**: a friendly, upbeat associate, not a script (wording modeled on Sarvam's Simran demo: "Oh, sure thing!", "pretty sweet, right?", "super easy on the pocket"): answer what was asked first, don't repeat the same question or sentence, vary wording, use the member's name sparingly, no hype words (`TONE` section in `voice_agent/prompt.py`).
- **Graceful close**: before hanging up, Natalie asks "Anything else I can help you with before I let you go?" and ends only when the member says no (goodbye and `end_call` in the same reply). She skips the question on opt-out, when the member is busy or has to go, or already said goodbye. Unclear or garbled replies get a short clarifying question, never a hang-up.
- **Card data** (card numbers, CVV, one-time codes) is redacted before it reaches the LLM. Natalie asks the member to pay in the app instead.
- **English only**: asked for another language, Natalie politely says she can only speak English for now.
- **Stays on topic**: small talk and compliments get a brief, warm reply, then she returns to the order. Off-topic requests are redirected.
- **No invented products or prices**: only items returned by `search_products` / `get_recommendations` are offered. A **human handoff** is offered (`handoff_to_human` tool).
- `customer_id` always comes from the signed state, never from model tool arguments. `place_order` is idempotent.

## Tests

```bash
uv run pytest                                    # unit + scripted API conversations (mocked LLM, no network)
uv run pytest -m e2e                             # browser e2e, fake mic/TTS (installed Chrome; PW_CHANNEL=chromium for bundled)
LLM_API_KEY=sk-... uv run pytest -m live -v      # real LLM evals (never in CI)
scripts/smoke.sh http://127.0.0.1:8000 [code]    # curl smoke test against any deployment
```

The scripted conversations cover the yes, no, "not now", off-topic, opt-out and tampered-state cases. They also cover the `/api/tts` proxy, using a mocked OpenAI.

## Deploy

### Vercel

1. `vercel` (or import the repo in the dashboard). The `vercel.json` config sends `/api/*` to `api/index.py` and serves `public/` as static files.
2. Set the environment variables `LLM_API_KEY`, `STATE_SECRET` and (recommended) `DEMO_ACCESS_CODE`.
3. Vercel serves over HTTPS, which the mic requires.
4. Run `scripts/smoke.sh https://<app>.vercel.app <code>`.

`maxDuration` is 60s. A turn normally completes in 1–4s.

### Render (free; UI, API and phone calls in one service)

Vercel can't host the phone path, because the call needs a WebSocket held open. Render's free Docker service can.

1. Push this repo to GitHub, a private repo is fine.
2. In Render, go to New → Blueprint, then pick the repo. `render.yaml` defines the service.
3. Fill in the prompted values: `LLM_API_KEY`, `DEMO_ACCESS_CODE`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`, `PHONE_ALLOWED_NUMBERS` and `DEEPGRAM_API_KEY`. `STATE_SECRET` is generated. `PUBLIC_BASE_URL` defaults to Render's `RENDER_EXTERNAL_URL`.
4. In Twilio Console, open Phone Numbers → your number → Voice. Set *A call comes in* to Webhook, `POST https://<service>.onrender.com/api/phone/voice`.
5. Open `https://<service>.onrender.com`. The phone card should say **Live**. Run `scripts/smoke.sh https://<service>.onrender.com <code>`.

The free tier sleeps after about 15 minutes idle, and waking takes about a minute. Twilio gives up on a webhook after about 15 s, so open the site before dialing in. *Call my phone* wakes the service itself.

### Any container host

```bash
docker build -t voice-agent-poc .
docker run -p 8000:8000 --env-file .env voice-agent-poc
```

The image runs as non-root and serves both the API and the UI. Put it behind TLS (Cloud Run, Render, Fly, ECS, Azure Container Apps…). Supply secrets from the platform's secret store; never bake them into the image.

### Rebuilding the CSS

`public/styles.css` is committed, so deploys need no Node build. After changing classes:

```bash
npx tailwindcss@3 -i styles/tailwind.css -o public/styles.css --minify
```

## Known limitations

- Web Speech recognition only works in Chromium browsers and sends audio to the browser vendor's service. Firefox is not supported.
- The orb's speaker level is simulated (word boundaries for the browser voice, a steady pulse while OpenAI audio plays).
- OpenAI voice adds one network round trip before the first sentence (typically 0.5–1 s).
- Without headphones, echo is filtered heuristically: a speech segment that started while the agent was speaking and mostly repeats her words is ignored. Loud speakers can still cause false barge-ins.
- The call state token is signed, not encrypted. The browser can read it, but tampering is rejected. It holds no secrets.

## Next (phase 5)

- Add a real database behind `Repository`.
- Streaming TTS playback (MediaSource) or ElevenLabs as another TTS provider.
- Server STT (Whisper / Deepgram).
- Transcript storage and analytics.
- More agents (payment reminder, appointment booking with `get_payment_due` / `book_slot`).
#   v o i c e - a g e n t - p o c  
 