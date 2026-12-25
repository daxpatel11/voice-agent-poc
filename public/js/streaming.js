// Streaming speech providers (bring your own keys; the browser talks to the vendors directly):
//   DeepgramSTT   - mic PCM over a WebSocket to Deepgram Nova-3: live partials + server-side end-of-turn.
//   ElevenLabsTTS - one WebSocket per sentence to ElevenLabs Flash; PCM chunks play as they arrive.
// Both implement the interfaces in speech.js and fall back to the browser providers on failure.

const DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen";
const ELEVEN_URL = "wss://api.elevenlabs.io/v1/text-to-speech";
export const ELEVEN_MODEL = "eleven_flash_v2_5";
const ELEVEN_RATE = 24000;
const DG_SPEAK_URL = "wss://api.deepgram.com/v1/speak";
const DG_TTS_RATE = 24000;
const MAX_TTS_IN_FLIGHT = 2; // current sentence + next (free tiers allow few concurrent requests)

// ---------- Speech-to-text: Deepgram -------------------------------------------------

/** Streaming speech-to-text: sends mic PCM over a WebSocket to Deepgram Nova-3, emits live partials,
 * finals and end-of-turn (speech_final / UtteranceEnd). Falls back to Web Speech if the socket fails. */
export class DeepgramSTT {
  constructor({ locale = "en-US", apiKey, getStream, fallback, onFallback = () => {}, endpointingMs = 450 }) {
    this.locale = locale;
    this.apiKey = apiKey;
    this.getStream = getStream;
    this.fallback = fallback;
    this.onFallback = onFallback;
    this.endpointingMs = endpointingMs;
    this.supported = true;
    this.failed = false;
    this.onPartial = () => {};
    this.onFinal = () => {};
    this.onError = () => {};
    this.onEndOfTurn = () => {};
    this._want = false;
    this._gen = 0;
    this._ws = null;
    this._ctx = null;
    this._pending = [];
    this._reconnects = [];
  }

  get label() { return this.failed ? "Browser" : "Deepgram"; }
  /** Deepgram decides end-of-turn (speech_final / UtteranceEnd); the browser fallback doesn't. */
  get endpointing() { return !this.failed; }
  /** Audio comes from the echo-cancelled getUserMedia stream. */
  get echoCancelled() { return !this.failed; }

  start() {
    this._want = true;
    if (this.failed) return this._startFallback();
    this._connect();
  }

  stop() {
    this._want = false;
    if (this.failed) this.fallback?.stop();
    else this._teardown();
  }

  setLocale(locale) {
    if (locale === this.locale) return;
    this.locale = locale;
    this.fallback?.setLocale(locale);
    if (this._want && !this.failed) {
      this._teardown();
      this._connect();
    }
  }

  async _connect() {
    const gen = ++this._gen;
    const stream = this.getStream?.();
    if (!stream) return this._fail("no microphone");
    let ctx;
    try {
      ctx = new AudioContext();
      await ctx.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
    } catch {
      ctx?.close();
      return this._fail("audio capture unavailable");
    }
    if (gen !== this._gen) return ctx.close();
    this._ctx = ctx;
    const factor = Math.max(1, Math.floor(ctx.sampleRate / 16000));
    const rate = Math.round(ctx.sampleRate / factor);
    const node = new AudioWorkletNode(ctx, "pcm16", { processorOptions: { factor, frameSamples: Math.round(rate * 0.04) } });
    node.port.onmessage = (e) => this._send(e.data);
    const mute = ctx.createGain();
    mute.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(node);
    node.connect(mute).connect(ctx.destination); // keeps the worklet pulled; outputs silence

    const params = new URLSearchParams({
      model: "nova-3", language: this.locale, encoding: "linear16", sample_rate: String(rate), channels: "1",
      interim_results: "true", smart_format: "true", endpointing: String(this.endpointingMs),
      utterance_end_ms: "1000", vad_events: "true",
    });
    const ws = new WebSocket(`${DEEPGRAM_URL}?${params}`, ["token", this.apiKey]);
    ws.binaryType = "arraybuffer";
    let opened = false;
    this._ws = ws;
    ws.onopen = () => {
      opened = true;
      this._pending.forEach((b) => ws.send(b));
      this._pending = [];
    };
    ws.onmessage = (e) => this._onMessage(e.data);
    ws.onclose = (e) => {
      if (gen !== this._gen) return;
      this._ws = null;
      if (!opened) return this._fail(e.reason || "connection refused (check the Deepgram key)");
      if (!this._want) return;
      // Unexpected drop mid-call: reconnect, but give up if it keeps happening.
      const t = performance.now();
      this._reconnects = this._reconnects.filter((x) => t - x < 60000).concat(t);
      if (this._reconnects.length > 3) return this._fail(e.reason || "connection keeps dropping");
      this._teardown();
      this._connect();
    };
  }

  _send(buf) {
    const ws = this._ws;
    if (ws?.readyState === WebSocket.OPEN) ws.send(buf);
    else if (ws?.readyState === WebSocket.CONNECTING && this._pending.length < 50) this._pending.push(buf); // ~2 s
  }

  _onMessage(data) {
    let msg;
    try { msg = JSON.parse(data); } catch { return; }
    if (msg.type === "Results") {
      const text = (msg.channel?.alternatives?.[0]?.transcript || "").trim();
      if (msg.is_final) {
        if (text) this.onFinal(text);
        if (msg.speech_final) this.onEndOfTurn();
      } else if (text) {
        this.onPartial(text);
      }
    } else if (msg.type === "UtteranceEnd") {
      this.onEndOfTurn();
    } else if (msg.type === "Error" || msg.err_code) {
      this.onError(msg.description || msg.err_msg || "Deepgram error");
    }
  }

  _teardown() {
    this._gen++;
    const ws = this._ws;
    this._ws = null;
    this._pending = [];
    if (ws) {
      try {
        if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "CloseStream" }));
        ws.close();
      } catch { /* already closed */ }
    }
    this._ctx?.close().catch(() => {});
    this._ctx = null;
  }

  _fail(why) {
    if (this.failed) return;
    this.failed = true;
    this._teardown();
    this.onFallback(why);
    if (this._want) this._startFallback();
  }

  _startFallback() {
    if (!this.fallback) return;
    this.fallback.onPartial = (t) => this.onPartial(t);
    this.fallback.onFinal = (t) => this.onFinal(t);
    this.fallback.onError = (c) => this.onError(c);
    this.fallback.setLocale(this.locale);
    this.fallback.start();
  }
}

// ---------- Audio output: gapless PCM playback --------------------------------------

/** Plays raw 16-bit PCM chunks from a TTS vendor gaplessly through Web Audio; can stop instantly
 * and reports how much was actually heard (used for barge-in and the orb). */
export class PcmPlayer {
  constructor() {
    this.ctx = new AudioContext();
    this.out = this.ctx.createGain();
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 512;
    this.out.connect(this.analyser).connect(this.ctx.destination);
    this._data = new Float32Array(this.analyser.fftSize);
  }

  resume() {
    return this.ctx.state === "suspended" ? this.ctx.resume().catch(() => {}) : Promise.resolve();
  }

  /** Current output level (0..1), for the orb. */
  level() {
    this.analyser.getFloatTimeDomainData(this._data);
    let sum = 0;
    for (const x of this._data) sum += x * x;
    return Math.sqrt(sum / this._data.length);
  }

  /** A stream of 16-bit little-endian PCM chunks, scheduled back to back as they arrive. */
  stream(rate, { onStart } = {}) {
    const ctx = this.ctx;
    const sources = new Set();
    let next = 0;
    let carry = null;
    let started = false;
    let ended = false;
    let stopped = false;
    let resolveDone;
    const done = new Promise((r) => (resolveDone = r));
    const settle = () => {
      if (ended && !sources.size && !stopped) resolveDone("done");
    };
    return {
      get started() { return started; },
      push: (bytes) => {
        if (stopped || ended) return;
        if (carry) {
          const merged = new Uint8Array(carry.length + bytes.length);
          merged.set(carry);
          merged.set(bytes, carry.length);
          bytes = merged;
          carry = null;
        }
        if (bytes.length % 2) {
          carry = bytes.slice(-1);
          bytes = bytes.subarray(0, bytes.length - 1);
        }
        const n = bytes.length / 2;
        if (!n) return;
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
        const buf = ctx.createBuffer(1, n, rate);
        const ch = buf.getChannelData(0);
        for (let i = 0; i < n; i++) ch[i] = view.getInt16(i * 2, true) / 32768;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(this.out);
        const at = Math.max(ctx.currentTime + 0.03, next);
        next = at + buf.duration;
        src.onended = () => {
          sources.delete(src);
          settle();
        };
        sources.add(src);
        src.start(at);
        if (!started) {
          started = true;
          setTimeout(() => !stopped && onStart?.(), Math.max(0, (at - ctx.currentTime) * 1000));
        }
      },
      end: () => {
        ended = true;
        settle();
      },
      stop: () => {
        if (stopped) return;
        stopped = true;
        for (const s of sources) {
          try { s.stop(); } catch { /* not started */ }
        }
        sources.clear();
        resolveDone("cancelled");
      },
      done,
    };
  }

  close() {
    this.ctx.close().catch(() => {});
  }
}

// ---------- Text-to-speech: ElevenLabs ------------------------------------------------

const b64ToBytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

/** Streaming text-to-speech: one ElevenLabs WebSocket per sentence (next one prefetched),
 * audio chunks played by PcmPlayer as they arrive. Falls back to the browser voice on failure. */
export class ElevenLabsTTS {
  constructor({ apiKey, voiceId, fallback, onFallback = () => {}, player = new PcmPlayer() }) {
    this.apiKey = apiKey;
    this.voiceId = voiceId;
    this.fallback = fallback;
    this.onFallback = onFallback;
    this.player = player;
    this.supported = true;
    this.failed = false;
    this._gen = 0;
    this._jobs = new Map(); // sentence text -> socket job (prefetched)
    this._warm = null;      // an open, authenticated socket waiting for the next sentence
    this._current = null;
  }

  get vendor() { return "ElevenLabs"; }
  get rate() { return ELEVEN_RATE; }
  get label() { return this.failed ? "Browser" : this.vendor; }
  /** Plays through Web Audio, which Chrome's echo canceller removes from the mic signal. */
  get echoCancelled() { return !this.failed; }

  /** Open a socket ahead of time so the first sentence skips the connection handshake. */
  warm() {
    if (this.failed || (this._warm && this._warm.ws.readyState <= WebSocket.OPEN)) return;
    this._warm = this._open();
  }

  _open() {
    const params = new URLSearchParams({ model_id: ELEVEN_MODEL, output_format: `pcm_${ELEVEN_RATE}` });
    const ws = new WebSocket(`${ELEVEN_URL}/${encodeURIComponent(this.voiceId)}/stream-input?${params}`);
    const job = { ws, chunks: [], done: false, error: null, sent: false, notify: () => {} };
    job.ready = new Promise((resolve) => {
      ws.onopen = () => {
        ws.send(JSON.stringify({
          text: " ",
          voice_settings: { stability: 0.5, similarity_boost: 0.8 },
          generation_config: { chunk_length_schedule: [50, 90, 120, 150] },
          xi_api_key: this.apiKey,
        }));
        resolve();
      };
    });
    ws.onmessage = (e) => {
      let m;
      try { m = JSON.parse(e.data); } catch { return; }
      if (m.audio) job.chunks.push(b64ToBytes(m.audio));
      else if (m.error || m.message) job.error = m.message || m.error;
      if (m.isFinal) job.done = true;
      job.notify();
    };
    ws.onclose = (e) => {
      if (this._warm === job) this._warm = null;
      if (!job.done) {
        if (job.sent && !job.chunks.length) job.error ??= e.reason || `connection closed (${e.code}); check the ElevenLabs key`;
        job.done = true;
      }
      job.notify();
    };
    return job;
  }

  _start(text) {
    let job = this._warm;
    this._warm = null;
    if (!job || job.ws.readyState > WebSocket.OPEN) job = this._open();
    job.sent = true;
    job.ready.then(() => {
      if (job.ws.readyState === WebSocket.OPEN) this._sendText(job.ws, text);
    });
    this._jobs.set(text, job);
    return job;
  }

  _sendText(ws, text) {
    ws.send(JSON.stringify({ text: text + " ", flush: true }));
    ws.send(JSON.stringify({ text: "" }));
  }

  _inFlight() {
    let n = 0;
    for (const j of this._jobs.values()) if (!j.done) n++;
    return n;
  }

  prefetch(text) {
    if (this.failed || this._jobs.has(text) || this._inFlight() >= MAX_TTS_IN_FLIGHT) return;
    this._start(text);
  }

  async speak(text, locale, opts = {}) {
    if (this.failed) return this.fallback.speak(text, locale, opts);
    const gen = this._gen;
    const job = this._jobs.get(text) || this._start(text);
    this._jobs.delete(text);
    await this.player.resume();
    if (gen !== this._gen) return "cancelled";
    const out = this.player.stream(this.rate, { onStart: opts.onStart });
    this._current = out;
    const pulse = setInterval(() => this.player.level() > 0.02 && opts.onBoundary?.(), 100); // orb follows real output
    let i = 0;
    job.notify = () => {
      while (i < job.chunks.length) out.push(job.chunks[i++]);
      if (job.done) out.end();
    };
    job.notify();
    const how = await out.done;
    clearInterval(pulse);
    if (this._current === out) this._current = null;
    if (gen !== this._gen || how === "cancelled") return "cancelled";
    if (!i && job.error) {
      this.failed = true;
      this.onFallback(job.error);
      return this.fallback.speak(text, locale, opts);
    }
    if (!out.started) opts.onStart?.(); // nothing to play: still show the sentence
    return how;
  }

  cancel() {
    this._gen++;
    for (const job of this._jobs.values()) {
      try { job.ws.close(); } catch { /* closed */ }
    }
    this._jobs.clear();
    this._current?.stop();
    this._current = null;
    this.fallback?.cancel();
  }

  close() {
    this.cancel();
    try { this._warm?.ws.close(); } catch { /* closed */ }
    this._warm = null;
    this.player.close();
  }
}

// ---------- Text-to-speech: Deepgram Aura-2 -------------------------------------------

/** Same streaming, prefetch and barge-in behaviour as ElevenLabs; only the wire protocol differs. */
/** Streaming text-to-speech via Deepgram Aura-2. Same playback/queueing as ElevenLabsTTS,
 * only the socket URL and message format differ. */
export class DeepgramTTS extends ElevenLabsTTS {
  get vendor() { return "Deepgram"; }
  get rate() { return DG_TTS_RATE; }

  _open() {
    const params = new URLSearchParams({ model: this.voiceId, encoding: "linear16", sample_rate: String(DG_TTS_RATE) });
    const ws = new WebSocket(`${DG_SPEAK_URL}?${params}`, ["token", this.apiKey]);
    ws.binaryType = "arraybuffer";
    const job = { ws, chunks: [], done: false, error: null, sent: false, notify: () => {} };
    job.ready = new Promise((resolve) => (ws.onopen = resolve));
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") {
        job.chunks.push(new Uint8Array(e.data));
      } else {
        let m;
        try { m = JSON.parse(e.data); } catch { return; }
        if (m.type === "Flushed") {
          job.done = true;
          try { ws.send(JSON.stringify({ type: "Close" })); } catch { /* closed */ }
        } else if (m.type === "Warning" || m.type === "Error") {
          job.error = m.description || m.code || "Deepgram error";
        }
      }
      job.notify();
    };
    ws.onclose = (e) => {
      if (this._warm === job) this._warm = null;
      if (!job.done) {
        if (job.sent && !job.chunks.length) job.error ??= e.reason || `connection closed (${e.code}); check the Deepgram key`;
        job.done = true;
      }
      job.notify();
    };
    return job;
  }

  _sendText(ws, text) {
    ws.send(JSON.stringify({ type: "Speak", text }));
    ws.send(JSON.stringify({ type: "Flush" }));
  }
}
