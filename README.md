# Voice Agents POC

A browser voice agent demo with **fake data**. It's modeled on the Sarvam.ai "Voice Agents" demo.

You press **Start Speaking** and *Simran* (a NovaMart cart-recovery agent) calls you about the iPad mini you left in your cart. She offers a deal (10% off + No Cost EMI) and walks you through app → cart → proceed to buy → payment. Then she confirms delivery and says goodbye. You can interrupt her (barge-in), pause the call, or ask her to switch to Hindi.

```
┌ Choose an agent ┐┌──── orb + Start/Pause + timer ────┐┌ Live transcript (Simran) ┐
│ Cart Recovery ● │ │   reacts to mic / speaker volume  │ │ agent / user bubbles    │
└─────────────────┘└───────────────────────────────────┘└─────────────────────────┘
```

## Architecture

```
Browser (holds transcript + signed call state)              Server (stateless FastAPI)
─────────────────────────────────────────────               ──────────────────────────────────────
SpeechProvider: Web Speech STT ──user_text──►  POST /api/agents/{id}/turn {history, state, user_text}
                                                  │ verify HMAC state → guardrails (opt-out, redact card data)
                                                  │ LLMProvider (OpenAI-compatible, streamed, tool calls)
                                                  │   tools: get_cart / get_offer / place_order → Repository (JSON)
SpeechProvider: speechSynthesis ◄── SSE ──────    ▼ sentence, sentence, …, tool, state{token}, done
 (speaks each sentence as it arrives; stops on barge-in)
```

| Concern | Implementation | Swap later for |
|---|---|---|
| LLM | `voice_agent/llm.py` `OpenAICompatibleProvider` (env-configured) | Any OpenAI-compatible API: OpenAI, Groq, Gemini, Azure, a gateway |
| Speech-to-text / text-to-speech | `public/js/speech.js` (Web Speech API, free) | ElevenLabs / OpenAI TTS, Whisper / Deepgram STT behind the same interface |
| Data | `voice_agent/repository.py` `JsonRepository` over `data/*.json` (read-only) | Postgres / Cosmos implementing the `Repository` protocol |
| Writes | `place_order` returns a fake order id stored in the call state | Real order API |
| Call state | HMAC-signed token round-tripped by the browser (`voice_agent/state.py`) | Server-side session store if needed |

The server stores nothing between turns. Each turn re-sends the history and a signed state token, so any instance can serve any turn. This works on serverless platforms and keeps the backend free of WebSockets.

### Layout

```
api/index.py                 Vercel / ASGI entrypoint (app = create_app())
voice_agent/
  app.py                     routes + SSE
  turn.py                    turn orchestration: guardrails → LLM ↔ tools loop → sentence stream
  llm.py                     LLMProvider + OpenAI-compatible streaming client
  demo_llm.py                scripted offline LLM (LLM_PROVIDER=fake) for tests / key-less demos
  prompt.py, tools.py, repository.py, state.py, text.py, agents.py, config.py
  agents/cart_recovery.yaml  one file per agent
data/*.json                  fake carts / offers / delivery estimates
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

The **Turn pipeline** panel under the call shows one timeline per turn, built from real measurements. The rows are:

| Lane | What's measured | Where |
|---|---|---|
| Mic · ASR | first partial → last final result (streams while you speak), then the endpoint silence wait (900 ms) | browser |
| LLM · tools | each LLM round (white tick = first token) and each tool call | server `metrics` SSE event |
| TTS | first audio → last audio (or barge-in) | browser |

- **First audio** is the time from your last recognized word to Simran's first audio.
- **Batch** is an estimate: what first audio would be if we waited for the full reply before speaking.

Each row shows its trace ID (`<call_id>-t<n>`). The server logs the same ID with the spans as a JSON `turn` log line, so you can match a row to the Vercel or container logs.

The **Scripted demo** provider streams at a realistic LLM pace (~350 ms first token) so the timeline is meaningful without a key.

## Bring your own API key (in the browser)

Click **AI settings** (top right) and choose a provider: OpenAI, Groq (free tier), Gemini (free tier), or **Scripted demo** (no key). Then paste your key and, optionally, a model name. If the server has no key of its own, the dialog opens automatically when you press Start.

- The key is kept in browser storage only. It uses `sessionStorage` by default; tick "Remember" for `localStorage`.
- Each turn sends the key as the `X-LLM-Key` header. The server uses it for that one request and never stores it; log lines mask anything key-shaped.
- The browser picks a provider **id**, never a URL. Base URLs are fixed server-side in `voice_agent/providers.py`, so the server can't be used as an open proxy.
- Users with their own key, or on the scripted demo, don't need `DEMO_ACCESS_CODE`, which only protects the server's key.
- A server key (`LLM_API_KEY`) is optional. Without one, every user must bring a key or use the scripted demo.

The key does pass through this app's server on its way to the provider, so only use deployments you trust. Sending it straight from the browser to the provider would skip the server, but it would move the agent logic and tools into the browser.

## Add an agent

Add a file `voice_agent/agents/<name>.yaml` (copy `cart_recovery.yaml`). It defines the persona, goal, ordered `steps`, allowed `tools`, `guardrails`, `languages` and `sample_transcript`. It shows up in the left panel automatically.

To add a new tool:
1. Implement it in `voice_agent/tools.py`.
2. Register it in the tool registry.
3. List it under the agent's `tools:`.

Unknown tool names fail at startup.

## Guardrails

- **Opt-out** ("stop calling", "opt out", "call mat karo", "कॉल मत करो"…) is handled deterministically before the LLM. The call ends politely.
- **Card data** (card numbers, CVV, OTP) is redacted before it reaches the LLM. Simran asks the user to pay in the app instead.
- **Stays on topic**: off-topic requests are redirected back to the cart. A **human handoff** is offered (`handoff_to_human` tool).
- `customer_id` always comes from the signed state, never from model tool arguments. `place_order` is idempotent.

## Tests

```bash
uv run pytest                                    # unit + scripted API conversations (mocked LLM, no network)
uv run pytest -m e2e                             # browser e2e, fake mic/TTS (installed Chrome; PW_CHANNEL=chromium for bundled)
LLM_API_KEY=sk-... uv run pytest -m live -v      # real LLM evals (never in CI)
scripts/smoke.sh http://127.0.0.1:8000 [code]    # curl smoke test against any deployment
```

The scripted conversations cover the yes, no, "not now", off-topic, opt-out, Hindi and tampered-state cases.

## Deploy

### Vercel

1. `vercel` (or import the repo in the dashboard). The `vercel.json` config sends `/api/*` to `api/index.py` and serves `public/` as static files.
2. Set the environment variables `LLM_API_KEY`, `STATE_SECRET` and (recommended) `DEMO_ACCESS_CODE`.
3. Vercel serves over HTTPS, which the mic requires.
4. Run `scripts/smoke.sh https://<app>.vercel.app <code>`.

`maxDuration` is 60s. A turn normally completes in 1–4s.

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

- Web Speech recognition only works in Chromium browsers and sends audio to the browser vendor's service. Firefox is not supported. Hindi voice quality depends on the voices installed on the OS.
- The orb's speaker level is simulated from word-boundary events, because `speechSynthesis` doesn't expose audio.
- Without headphones, echo is filtered heuristically: a speech segment that started while the agent was speaking and mostly repeats her words is ignored. Loud speakers can still cause false barge-ins.
- The call state token is signed, not encrypted. The browser can read it, but tampering is rejected. It holds no secrets.

## Next (phase 5)

- Add a real database behind `Repository`.
- Higher quality TTS (ElevenLabs / OpenAI) via an `/api/tts` proxy implementing the TTS provider in `speech.js`.
- Server STT (Whisper / Deepgram).
- Transcript storage and analytics.
- More agents (payment reminder, appointment booking with `get_payment_due` / `book_slot`).
