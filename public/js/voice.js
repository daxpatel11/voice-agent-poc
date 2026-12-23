// VoiceSession: the browser-side call loop.
//   mic -> STT (partials, end-of-speech) -> POST turn -> streamed sentences -> TTS queue
//   barge-in: user speech while the agent talks cancels TTS immediately.
// The browser owns the transcript (history) and the signed call-state token; the server keeps nothing.

import { streamTurn, ApiError } from "./api.js";

const END_OF_SPEECH_MS = 900;     // silence after a final result before we send the turn
const STALE_PARTIAL_MS = 2200;    // partial with no final for this long is treated as final
const PREV_TURN_WAIT_MS = 4000;   // wait for the previous stream (to get its state token) before sending

const now = () => performance.now();

const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);

export class VoiceSession {
  constructor({ agent, stt, tts, orb, ui, getAccessCode, getHeaders }) {
    this.agent = agent;
    this.stt = stt;
    this.tts = tts;
    this.orb = orb;
    this.ui = ui;
    this.getAccessCode = getAccessCode;
    this.getHeaders = getHeaders;
    this.reset();

    stt.onPartial = (t) => this._onPartial(t);
    stt.onFinal = (t) => this._onFinal(t);
    stt.onError = (code) => this.ui.onError(code === "not-allowed" ? "Microphone access was blocked. You can type instead." : `Speech recognition error: ${code}`);
  }

  reset() {
    this.history = [];
    this.token = null;
    this.state = null;
    this.status = "idle";
    this.paused = false;
    this.ended = false;
    this._queue = [];
    this._speakingNow = null;
    this._recentAgentWords = new Set();
    this._utterance = "";
    this._partial = "";
    this._eosTimer = null;
    this._staleTimer = null;
    this._turnSeq = 0;
    this._inflight = null;
    this._abort = null;
    this._streamDone = true;
    this._interrupted = false;
    this._spokenThisTurn = [];
    this._pendingReply = null;
    this._segEcho = null; // echo classification of the current recognition segment
    // Per-turn pipeline timings (performance.now() ms). See ui.onTurnMetrics.
    this._uttStartAt = null;   // first partial/final of the user's utterance (ASR streaming starts)
    this._lastFinalAt = null;  // last final ASR result (≈ user stopped speaking)
    this._timing = null;       // the turn being measured
  }

  get locale() {
    const code = this.state?.language || this.agent.default_language;
    return (this.agent.languages.find((l) => l.code === code) || this.agent.languages[0]).speech_locale;
  }

  get active() {
    return !this.ended && this.status !== "idle";
  }

  async start({ withMic = true } = {}) {
    this.reset();
    this._setStatus("thinking");
    if (withMic && this.stt.supported) {
      this.stt.setLocale(this.locale);
      this.stt.start();
    }
    await this._sendTurn("");
  }

  pause() {
    if (!this.active || this.paused) return;
    this.paused = true;
    this.stt.stop();
    this._stopSpeaking();
    this._clearEos();
    this._setStatus("paused");
  }

  resume() {
    if (!this.paused || this.ended) return;
    this.paused = false;
    if (this.stt.supported) {
      this.stt.setLocale(this.locale);
      this.stt.start();
    }
    this._setStatus(this._streamDone ? "listening" : "thinking");
  }

  end(reason = "user") {
    if (this.ended) return;
    this.ended = true;
    this.stt.stop();
    this._stopSpeaking();
    this._clearEos();
    this._abort?.abort();
    this._setStatus("idle");
    this.ui.onEnded({ reason, state: this.state });
  }

  /** Typed input (accessibility / no-mic fallback) goes through the same path as speech. */
  sendText(text) {
    if (!this.active || !text.trim()) return;
    if (this.paused) this.resume();
    this._bargeIn();
    this._sendTurn(text.trim(), { typed: true });
  }

  // ---- STT handling -------------------------------------------------------

  _isEcho(text) {
    // The mic can pick up our own TTS. A recognition segment is echo only if it began while the agent was
    // audible and keeps matching what the agent said. Segments that start after playback are always the user
    // (who often repeats words from the question, e.g. "done", "one-time payment").
    const words = norm(text);
    if (!words.length) return true;
    const matches = words.filter((w) => this._recentAgentWords.has(w)).length / words.length >= 0.6;
    if (this._segEcho === null) this._segEcho = this._agentAudible() && matches;
    else if (this._segEcho) this._segEcho = matches;
    return this._segEcho;
  }

  _agentAudible() {
    return Boolean(this._speakingNow) || this._queue.length > 0;
  }

  _onPartial(text) {
    if (this.paused || this.ended || this._isEcho(text)) return;
    this._uttStartAt ??= now();
    this._bargeIn();
    this._partial = text;
    this.ui.onUserPartial((this._utterance + " " + text).trim());
    this._clearEos();
    this._staleTimer = setTimeout(() => this._onFinal(this._partial), STALE_PARTIAL_MS);
    if (this.status !== "listening") this._setStatus("listening");
  }

  _onFinal(text) {
    const echo = !text || this._isEcho(text);
    this._segEcho = null;
    if (this.paused || this.ended || echo) return;
    this._uttStartAt ??= now();
    this._lastFinalAt = now();
    this._bargeIn();
    clearTimeout(this._staleTimer);
    this._partial = "";
    this._utterance = (this._utterance + " " + text).trim();
    this.ui.onUserPartial(this._utterance);
    clearTimeout(this._eosTimer);
    this._eosTimer = setTimeout(() => {
      const said = this._utterance;
      const asr = { speechStart: this._uttStartAt, asrFinal: this._lastFinalAt, endpoint: now() };
      this._utterance = "";
      this._uttStartAt = this._lastFinalAt = null;
      if (said) this._sendTurn(said, asr);
    }, END_OF_SPEECH_MS);
  }

  _clearEos() {
    clearTimeout(this._eosTimer);
    clearTimeout(this._staleTimer);
  }

  _bargeIn() {
    if (!this._agentAudible()) return;
    if (this._timing && !this._timing.interruptedAt) this._timing.interruptedAt = now();
    this._interrupted = true;
    this._stopSpeaking();
    this.ui.onBargeIn?.();
    this._finishTurnIfIdle(); // commit what was heard before the next user turn is recorded
    this._setStatus("listening");
  }

  // ---- Turns ----------------------------------------------------------------

  async _sendTurn(userText, asr = {}) {
    const seq = ++this._turnSeq;
    // Let the previous stream finish (it carries the new state token); abort if it takes too long.
    if (this._inflight) {
      const timeout = new Promise((r) => setTimeout(r, PREV_TURN_WAIT_MS, "timeout"));
      if ((await Promise.race([this._inflight, timeout])) === "timeout") this._abort?.abort();
      await this._inflight.catch(() => {});
    }
    if (seq !== this._turnSeq || this.ended) return; // superseded by a newer utterance

    this._timing = { seq, userText, ...asr, request: now(), tools: [] };
    if (userText) {
      this.ui.onUserFinal(userText);
      this.history.push({ role: "user", content: userText });
    }
    this._interrupted = false;
    this._spokenThisTurn = [];
    this._recentAgentWords = new Set();
    this._streamDone = false;
    this._pendingReply = null;
    this._setStatus("thinking");
    this.ui.onAgentTurnStart(seq);

    const body = { history: this.history.slice(0, userText ? -1 : undefined), state: this.token, user_text: userText };
    this._abort = new AbortController();
    this._inflight = streamTurn(this.agent.id, body, {
      signal: this._abort.signal,
      accessCode: this.getAccessCode?.(),
      extraHeaders: this.getHeaders?.(),
      onEvent: (ev) => this._onEvent(seq, ev),
    })
      .catch((err) => {
        if (err.name === "AbortError") return;
        if (err instanceof ApiError && err.status === 401) this.ui.onAccessDenied?.();
        this.ui.onError(err.message || "Network error");
      })
      .finally(() => {
        this._streamDone = true;
        this._finishTurnIfIdle();
      });
    return this._inflight;
  }

  _onEvent(seq, ev) {
    const t = this._timing?.seq === seq ? this._timing : null;
    if (t) {
      t.firstByte ??= now();
      if (ev.type === "sentence") t.firstSentence ??= now();
      if (ev.type === "tool") t.tools.push({ name: ev.name, at: now() });
      if (ev.type === "done") t.done = now();
      if (ev.type === "metrics") t.server = ev;
    }
    switch (ev.type) {
      case "sentence":
        if (this._interrupted || this.paused || !this.tts.supported) {
          // Not spoken (user barged in / paused / no TTS): still show it so nothing is lost.
          if (!this._interrupted) this._showSentence(seq, ev);
          return;
        }
        this._queue.push({ seq, ...ev });
        this.tts.prefetch?.(ev.text, ev.locale);
        this._pump();
        break;
      case "user_redacted": {
        const last = this.history.findLast((m) => m.role === "user");
        if (last) last.content = ev.text;
        this.ui.onUserRedacted(ev.text);
        break;
      }
      case "tool":
        this.ui.onTool(ev);
        break;
      case "state": {
        const prevLocale = this.locale;
        this.token = ev.token;
        this.state = ev.state;
        this.ui.onState(ev.state);
        if (this.locale !== prevLocale) this.stt.setLocale(this.locale);
        break;
      }
      case "error":
        if (ev.code !== "llm_error") this.ui.onError(ev.message);
        break;
      case "done":
        this._pendingReply = ev.reply;
        break;
    }
  }

  _showSentence(seq, ev) {
    this._spokenThisTurn.push(ev.text);
    norm(ev.text).forEach((w) => this._recentAgentWords.add(w));
    this.ui.onAgentSentence(seq, ev.text, ev.lang);
  }

  async _pump() {
    if (this._speakingNow || !this._queue.length || this.paused) return;
    const item = this._queue.shift();
    this._speakingNow = item;
    norm(item.text).forEach((w) => this._recentAgentWords.add(w));
    this._setStatus("speaking");
    const t = this._timing?.seq === item.seq ? this._timing : null;
    await this.tts.speak(item.text, item.locale, {
      onStart: () => {
        if (t) t.firstAudio ??= now();
        this._showSentence(item.seq, item);
      },
      onBoundary: () => this.orb.bumpSpeaker(),
    });
    if (t && !t.interruptedAt) t.audioEnd = now();
    if (this._speakingNow === item) this._speakingNow = null;
    if (this._queue.length) this._pump();
    else this._finishTurnIfIdle();
  }

  _stopSpeaking() {
    this._queue = [];
    this._speakingNow = null;
    this.tts.cancel();
  }

  _finishTurnIfIdle() {
    if (!this._streamDone || this._agentAudible()) return;
    if (this._timing) {
      this._timing.done ??= now();
      this.ui.onTurnMetrics?.(this._timing);
      this._timing = null;
    }
    if (this._pendingReply !== null || this._spokenThisTurn.length) {
      // History records what the user actually heard (barge-in truncates it).
      const heard = this._interrupted ? this._spokenThisTurn.join(" ") + " …" : this._pendingReply || this._spokenThisTurn.join(" ");
      if (heard.trim() && heard.trim() !== "…") this.history.push({ role: "assistant", content: heard.trim() });
      this._pendingReply = null;
      this._spokenThisTurn = [];
    }
    if (this.state?.ended && !this.ended) {
      this.end(this.state.end_reason || "completed");
      return;
    }
    if (!this.paused && !this.ended) this._setStatus("listening");
  }

  _setStatus(status) {
    this.status = status;
    this.orb.setMode(this.paused ? "paused" : status);
    this.ui.onStatus(status);
  }
}
