# Code walkthrough: how the voice agent works

A learning guide. Read it top to bottom once, then use it as a map when you open a file.

## 1. The big picture

```
 Browser (holds everything between turns)                         Server (FastAPI, stateless)
 ───────────────────────────────────────                          ───────────────────────────
 mic ─► STT (Deepgram / Web Speech)
         │ partial text (live) ─► transcript panel
         │ final text + "end of turn"
         ▼
 VoiceSession._sendTurn ── POST /api/agents/{id}/turn ──────────► app.turn()
   body: {history, state(token), user_text}                          │ verify signed state
   headers: X-LLM-Provider / X-LLM-Key (your key)                    ▼
                                                                  turn.run_turn()
                                                                     │ guardrails (opt-out, card numbers)
                                                                     │ prompt = system + history + call context
                                                                     │ LLM stream ──► sentence splitter
 ◄──────────── SSE: sentence, sentence, tool, ..., state, done ──────┤ tool calls ──► tools.py ──► repository (JSON)
         │                                                           │ sign new state
         ▼                                                         (forgets everything)
 TTS queue (ElevenLabs / Deepgram Aura / OpenAI / browser)
   speaks sentence 1 while sentence 2 is still being generated
         │
 speaker ─► orb animation;   user talks over it ─► VAD ─► barge-in (stop TTS)
```

Three ideas make the whole design:

1. **Cascaded pipeline**: speech-to-text → LLM → text-to-speech. Each stage is swappable behind an interface.
2. **Streaming everywhere**: words stream in from STT, tokens stream out of the LLM, and each finished
   *sentence* is spoken immediately. That is why first audio arrives in about 1 s instead of after the whole reply.
3. **Stateless server**: the browser sends the full history and a signed state token with every turn. Any server
   instance (Vercel function, WCNP pod) can answer any turn. No database, no sticky sessions, no WebSockets to our server.

**Default with nothing connected:** browser speech (Web Speech API for STT, `speechSynthesis` for TTS) and the
offline scripted LLM (`demo_llm.py`). Connecting a vendor in **API Configuration** upgrades that one stage.

## 2. Follow one turn, step by step

Say Natalie asked *"Would you like to hear about the deal?"* and you say *"Sure"*.

| # | Where | What happens | Why |
|---|---|---|---|
| 1 | `public/js/streaming.js` `DeepgramSTT` (or `speech.js` `WebSpeechSTT`) | Mic audio streams to Deepgram; partial words come back live; Deepgram signals end of turn after a short silence | Live partials make the UI feel responsive; the vendor's endpointer tells a cough from speech better than a timer |
| 2 | `public/js/voice.js` `VoiceSession` | Gets the final text, stamps timings (`asrFinal`), calls `_sendTurn("Sure")` | One place owns the call loop |
| 3 | `public/js/api.js` `streamTurn` | `fetch` POST with `{history, state, user_text}`, reads the SSE stream | Plain HTTP works on Vercel and behind proxies; no WebSocket server needed |
| 4 | `voice_agent/app.py` `turn()` | Checks the access code (if any), finds the agent, **verifies the HMAC-signed state** | The browser holds state, so the server must detect tampering |
| 5 | `voice_agent/turn.py` `run_turn()` | Redacts card numbers, checks opt-out ("stop calling me") **before** the LLM | Guardrails must work even if the LLM misbehaves or is down |
| 6 | `voice_agent/prompt.py` | Builds `[system prompt][history][call context + "Sure"]` | Static parts first so providers can **cache** the prefix (cheaper, faster) |
| 7 | `voice_agent/llm.py` `OpenAICompatibleProvider.stream` | Streams tokens / tool calls from OpenAI, Groq, Gemini or Sarvam (same API shape) | One client for every OpenAI-compatible vendor |
| 8 | `voice_agent/text.py` `SentenceSplitter` | Turns the token stream into whole sentences | TTS needs full sentences to sound natural |
| 9 | `turn.py` (tool loop) | If the LLM asks for `get_offer`, runs it (`tools.py` → `repository.py` → `data/offers.json`), sends the result back to the LLM, streams the next round | This is how the agent uses tools on fake data |
| 10 | `app.py` `events()` | Each event is sent as SSE: `sentence`, `tool`, `metrics`, then `state` (new signed token) and `done` | The browser can start speaking on the first `sentence` event |
| 11 | `voice.js` `_pump()` + TTS provider | Queues sentences and speaks them in order (prefetches the next one) | Low latency without overlapping speech |
| 12 | `public/js/app.js` | Draws bubbles, tool chips, the timer, the orb state and a latency row (`pipeline.js`) | UI is separate from call logic |

If you start talking while Natalie speaks: `vad.js` notices sustained voice (~200 ms) → `VoiceSession` stops TTS
(barge-in). If no words follow within ~1.5 s it was a cough and she resumes; otherwise the history records
`… [interrupted by user at mm:ss]`, and the server turns that into a note so the LLM knows what you actually heard
(see section 6).

## 3. Backend files (Python, `voice_agent/`)

| File | Main class / function | What it does | Why it exists |
|---|---|---|---|
| `api/index.py` | `app` | Entry point for Vercel and `uvicorn api.index:app` | Vercel looks for `api/index.py` |
| `app.py` | `create_app()`, `turn()`, `tts()`, `RevalidatingStaticFiles` | HTTP routes, dependency wiring (which LLM, which repo), SSE encoding, static UI with no-cache headers | Thin web layer; no business logic |
| `config.py` | `Settings`, `get_settings()` | Reads env vars / `.env` (keys, state secret, access code) | Secrets never in code; same code on Vercel, WCNP (Akeyless) and laptop |
| `agents.py` | `AgentConfig`, `Persona`, `Step`, `load_agents()` | Loads and validates `agents/*.yaml` | **Adding an agent = adding a YAML file** |
| `agents/cart_recovery.yaml` | – | Persona, goal, ordered steps, allowed tools, guardrails, sample transcript | Behaviour is editable without code |
| `turn.py` | `run_turn()`, `TurnRequest` | One turn: guardrails → prompt → LLM stream → tools → events → new state | Pure async generator, unit-tested with a fake LLM |
| `prompt.py` | `build_system_prompt`, `build_call_context` | Turns YAML + state into LLM messages, cache-friendly order | Prompt wording in one place |
| `llm.py` | `LLMProvider` (interface), `OpenAICompatibleProvider`, `FakeLLM` | Streams `TextDelta` / `ToolCall` events from any OpenAI-compatible API | Swap vendors by config; CI uses `FakeLLM` and never calls a real model |
| `providers.py` | `ProviderPreset`, `PRESETS`, `scrub_secrets` | Fixed list of allowed vendors (base URL, default model) | The browser sends only a preset **id**, so the server can't be abused as a proxy (SSRF); keys are scrubbed from logs |
| `demo_llm.py` | `ScriptedDemoLLM`, `PacedDemoLLM` | Offline keyword-driven "LLM" that walks the cart script | Default when nothing is connected; e2e tests with no key |
| `tools.py` | `Tool`, `ToolContext`, `get_cart`, `get_offer`, `place_order`, `end_call`, `handoff_to_human`, `tools_for()` | Functions the LLM may call, plus their JSON schemas | Writes (`place_order`) only change call state → fake confirmations, no DB |
| `repository.py` | `Repository` (interface), `JsonRepository` | Read-only access to `data/*.json` | Swap for Cosmos/Postgres later without touching tools |
| `state.py` | `CallState`, `sign_state`, `verify_state` | What the call remembers (language, cart, orders, ended…) as an HMAC-signed token | Server stays stateless *and* tamper-proof |
| `text.py` | `SentenceSplitter`, `is_opt_out`, `redact_payment_data`, `detect_lang` | Streaming sentence splitting and rule-based guardrails | Deterministic safety that doesn't depend on the LLM |
| `tts.py` | `synthesize()` | Thin proxy to OpenAI text-to-speech (one sentence per request) | OpenAI TTS can't be called from the browser directly (CORS) |

## 4. Frontend files (`public/js/`)

| File | Main class | What it does | Why it exists |
|---|---|---|---|
| `app.js` | page controller (`boot`, `renderActiveAgent`, `toolLine`, `openSettings`, …) | Wires the 3 panels, the Connectors dialog (`stageOptions` → `renderStages` → `refreshStages`; `turnHeaders` falls back to the scripted demo), transcript, telemetry; creates a `VoiceSession` per call | All DOM work lives here, so voice logic stays testable |
| `voice.js` | `VoiceSession` | The call loop: start/pause/mute/end, STT callbacks, `_sendTurn`, `_pump` (TTS queue), barge-in, timings | The heart of the browser side |
| `api.js` | `streamTurn`, `getJSON`, `ApiError` | POST + read SSE from a `fetch` body | `EventSource` can't POST, so we parse SSE ourselves |
| `speech.js` | `WebSpeechSTT`, `BrowserTTS`, `OpenAITTS`, `createSpeechProviders()` | The **SpeechProvider** interface and free browser implementations; the factory picks providers from settings | Swap speech vendors without touching `voice.js` |
| `streaming.js` | `DeepgramSTT`, `ElevenLabsTTS`, `DeepgramTTS`, `PcmPlayer` | WebSockets straight from the browser to Deepgram/ElevenLabs with your key; plays PCM chunks as they arrive | Best latency and accuracy; falls back to browser speech on failure |
| `pcm-worklet.js` | `Pcm16Processor` | Audio-thread code: mic audio → 16-bit 16 kHz PCM frames | Deepgram needs raw PCM; worklets don't block the UI |
| `vad.js` | `VoiceActivityDetector` | "Is the user talking?" on the echo-cancelled mic: Silero speech score (ignores fans, claps, typing) + loudness above Natalie's predicted echo | Barge-in in ~200 ms, faster than waiting for words |
| `silero.js` | `SileroStream` | Runs the vendored Silero VAD model (onnxruntime-web) on 32 ms frames of 16 kHz mic audio | Trained speech-vs-noise decision, ~0.2 ms per frame |
| `orb.js` | `Orb` | Animates the orb from mic and speaker level | Visual feedback; respects reduced motion |
| `pipeline.js` | `analyzeTurn`, `PipelineView` | Turns per-turn timestamps into latency bars (ASR, endpoint, LLM, tool, TTS, first audio) | Shows where time goes; first audio is what users feel |
| `settings.js` | `loadConnectorKeys`, `saveConnectors`, `llmHeaders`, … | One key per vendor (connectors) plus the active choice per stage, kept in this browser only (session or local storage). `saveConnectors` also writes the older `llmSettings` / `speechSettings` shapes, so header and speech code didn't change | Bring-your-own-key without storing keys on the server |

`index.html` is the markup; `styles/tailwind.css` → `public/styles.css` is the styling (rebuild with Tailwind, see README).

## 5. Why it is built this way (trade-offs)

| Decision | Alternative | Why we chose it |
|---|---|---|
| Stateless HTTP + SSE | WebSocket server, Redis session | Runs unchanged on Vercel and WCNP; any instance serves any turn |
| Signed state token in the browser | Server-side session store | No DB; HMAC stops users from editing their cart/orders |
| Sentence-by-sentence TTS | Wait for the full reply | First audio in ~1 s instead of several seconds |
| Deterministic guardrails before the LLM | Trust the prompt | Opt-out and card-number blocking must never fail |
| YAML agents | Hard-coded prompts | New agent without new code |
| Interfaces (`LLMProvider`, `Repository`, SpeechProvider) | Call vendors directly | Swap OpenAI → Groq, JSON → Cosmos, browser speech → approved vendor |
| Browser talks to Deepgram/ElevenLabs directly | Proxy audio through our server | Lower latency, no audio through serverless functions, key stays in your browser |

## 6. Making it feel human: conversation features, class by class

Each feature below lives in one or two places. Read the class, then the test that pins the behaviour.

| Feature | What the caller notices | Where it lives | How it works | Test |
|---|---|---|---|---|
| **Barge-in** | Talk over Natalie and she stops within ~0.2 s | `vad.js` `VoiceActivityDetector._tick`, `voice.js` `_onVadSpeech` / `_bargeIn` | Every 20 ms: is the mic louder than the background *and* louder than Natalie's own predicted echo (`_echoLimit`), *and* does Silero say it's speech? ~200 ms of that → stop the audio and "hold" it | `test_vad_*` in `tests/test_e2e.py` |
| **False-interruption resume** | A cough or door bang pauses her, then she carries on | `voice.js` `_onVadSpeech` → `_resumeHeld` | The VAD only *pauses* (keeps the sentences in `_held`). If no words arrive from STT within `FALSE_BARGE_MS` (1.5 s), the held sentences go back to the queue | `test_vad_false_interruption_resumes_agent` |
| **Fan / noise immunity** | A fan doesn't make her stop | `silero.js` `SileroStream`, `SileroModel.score` | A small neural speech detector (Silero, 2 MB ONNX) runs in the browser on 32 ms frames; fans score ~0.06, speech ~0.9 | `test_silero_scores_speech_high_and_a_fast_fan_low` |
| **Backchannels** | Saying "okay", "yeah", "mm-hmm" while she talks doesn't cut her off | `voice.js` `isBackchannel`, `_onPartial`, `_onFinal`, `_finishTurnIfIdle` | Short acknowledgement-only text over the agent is parked in `_backchannel` instead of interrupting. If her last sentence was a question, it's sent as your answer when she finishes | `test_backchannel_over_the_agent_does_not_interrupt_and_answers_her_question` |
| **Interruption context** | After you cut in, she answers you instead of repeating herself, and never reads the marker aloud | `voice.js` `_finishTurnIfIdle` writes the marker; `turn.py` `_sanitize_history` / `strip_interrupt_marker` | The browser stores what you heard + `[interrupted by user at mm:ss]`. The server removes the marker from the LLM's own messages (otherwise the model imitates it) and adds a call-context note "they only heard: …". Any marker the model still emits is stripped before TTS | `test_interrupt_marker_never_reaches_the_llm_or_the_speaker` |
| **Hold phrases** | "One sec, I'm opening your cart." while a tool runs | `turn.py` `HOLD_PHRASES`, `pick_hold_phrase` | If the model calls a tool before saying anything, a phrase she hasn't used yet this call is spoken immediately | `test_hold_phrases_vary_and_dont_repeat_within_a_call` |
| **Fillers** | "Let me see." if the reply is slow | `voice.js` `_armFiller`, `FILLERS` | If nothing is audible `FILLER_AFTER_MS` (1.2 s) after you stop, say a short filler; never on the greeting or two turns in a row | `test_slow_reply_gets_one_filler_but_greeting_does_not` |
| **Tone** | Sounds like a friendly associate, not a script | `prompt.py` `build_system_prompt` (TONE section), persona `style` in the YAML | Wording examples (modeled on Sarvam's demo), "answer first, let them lead", "never repeat a sentence" | `test_prompt_*` in `tests/test_turn.py` |
| **No pressure** | "I'll do it myself" → a cheerful tip, no re-pitch | YAML guardrail + `prompt.py` "Never pressure" rule; `tools.py` `end_call` reason `self_serve` | Guardrails in the prompt override the script; the scripted demo mirrors it with `_SELF_SERVE` in `demo_llm.py` | `test_doing_it_themselves_closes_warmly_without_pushing` |
| **Graceful close** | "Anything else I can help you with before I let you go?" before hanging up | `prompt.py` closing rule, YAML `close` step, `end_call` tool description | The model must ask first and call `end_call` only after "no", in the same reply as the goodbye. Busy / opt-out / explicit "bye" skip the question | `test_declining_asks_if_anything_else_before_ending` |
| **Ending exactly once** | One goodbye, then the call ends | `turn.py` tool loop (`ended_before_round`), `voice.js` `_finishTurnIfIdle` → `end()` | After `end_call`, one more LLM round produces the goodbye; tool calls in it are ignored. Tools stay in the request (Sarvam rejects tool history without tools). If that round fails, the canned `goodbye` is spoken | `test_end_call_happens_once_and_the_goodbye_round_keeps_tools`, `test_failed_goodbye_round_still_says_goodbye` |
| **Garbled speech** | "I can't go" (misheard) gets "Sorry, did you mean…?" instead of a hang-up | `prompt.py` "Only end the call when the customer clearly says so" | Tells the model STT text can be wrong; clarify rather than act | `test_prompt_asks_to_clarify_garbled_replies_before_ending` |
| **Opt-out** | "Stop calling me" ends the call even if the LLM is down | `text.py` `is_opt_out`, `turn.py` `CANNED["opt_out"]` | Regex check *before* the LLM; deterministic | `test_opt_out_is_deterministic_and_never_calls_llm` |

Lesson behind most of these: **decide in code what must never go wrong** (opt-out, card numbers, ending once,
markers), and **steer with the prompt what should feel natural** (tone, closing, clarifying).

## 7. Suggested reading order

1. `voice_agent/agents/cart_recovery.yaml`: what the agent should do.
2. `voice_agent/turn.py` `run_turn()`: one turn on the server.
3. `voice_agent/tools.py` + `repository.py`: how fake data is read and "written".
4. `public/js/voice.js` `VoiceSession`: the browser call loop.
5. `public/js/streaming.js`: real-time speech vendors.
6. `tests/test_api.py`: scripted conversations (yes / no / not now / off-topic / opt-out) show behaviour end to end.

Try it: start a call with DevTools → Network open and click the `turn` request to watch SSE events arrive.
Each latency row has a trace id that matches a JSON line in the server log.
