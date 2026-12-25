// VoiceSession: the browser-side call loop.
//   mic -> STT (partials, end-of-speech) -> POST turn -> streamed sentences -> TTS queue
//   barge-in: user speech while the agent talks cancels TTS immediately. With echo-cancelled audio
//   (OpenAI/ElevenLabs voices) a local voice-activity detector stops playback ~200 ms into the user's speech;
//   if no words follow it was a cough/noise and the agent resumes. Real interruptions are recorded in the
//   history as "[interrupted by user at mm:ss]" so the LLM knows what was heard.
//   Backchannels ("okay", "yeah", "mm-hmm") said over the agent don't interrupt her, like on a real call.
//   If her last sentence was a question, the backchannel is sent as the answer once she finishes.
// Fillers: if the reply is slow (nothing spoken FILLER_AFTER_MS after the user stopped), say a short
//   "Let me see." like a person would. Never on the greeting, at most once per turn, not on back-to-back turns,
//   and not counted as "first audio" in the pipeline timings. (Tool-call hold phrases come from the server.)
// The browser owns the transcript (history) and the signed call-state token; the server keeps nothing.

import { streamTurn, ApiError } from "./api.js";
import { VoiceActivityDetector } from "./vad.js";
import { SileroStream } from "./silero.js";

const END_OF_SPEECH_MS = 600;     // browser STT: silence after a final result before we send the turn
const STT_EOT_FALLBACK_MS = 1500; // streaming STT decides end of turn; this only covers a missed signal
const FALSE_BARGE_MS = 1500;      // VAD stopped the agent but no words followed: resume speaking
const STALE_PARTIAL_MS = 2200;    // partial with no final for this long is treated as final
const PREV_TURN_WAIT_MS = 4000;   // wait for the previous stream (to get its state token) before sending
const FILLER_AFTER_MS = 1200;     // reply still silent this long after the turn was sent: say a filler
const FILLERS = ["Let me see.", "One sec.", "Hmm, let me check.", "Just a moment."];

const now = () => performance.now();

const BACKCHANNEL = new Set(["ok", "okay", "yeah", "yea", "yes", "yep", "yup", "sure", "right", "alright", "cool",
  "uh", "huh", "um", "uhm", "mm", "hmm", "mhm", "mmhmm", "hm", "ah", "oh", "got", "it", "i", "see", "gotcha", "great", "fine"]);
const MAX_BACKCHANNEL_WORDS = 3;

const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);

/** "okay", "yeah yeah", "mm-hmm", "got it": acknowledgement only, no request or new information. */
export const isBackchannel = (text) => {
  const words = norm(text.replace(/-/g, ""));
  return words.length > 0 && words.length <= MAX_BACKCHANNEL_WORDS && words.every((w) => BACKCHANNEL.has(w));
};

/** The call loop for one call: listens (STT), decides end of speech, sends the turn to the server,
 * speaks streamed sentences (TTS), handles barge-in, pause/resume and the transcript/history. */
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
    stt.onEndOfTurn = () => this._onEndOfTurn();
    stt.onError = (code) => this.ui.onError(code === "not-allowed" ? "Microphone access was blocked. You can type instead." : `Speech recognition error: ${code}`);
    this.vad = tts.echoCancelled
      ? new VoiceActivityDetector({
          getAnalyser: () => orb.analyser,
          isAgentPlaying: () => Boolean(this._speakingNow?.started) && this.tts.echoCancelled,
          getSpeakerLevel: tts.player ? () => (this.tts.failed ? undefined : this.tts.player.level()) : null,
          speechModel: new SileroStream({ getStream: () => orb.stream }),
          onSpeech: () => this._onVadSpeech(),
        })
      : null;
  }

  reset() {
    this.history = [];
    this.token = null;
    this.state = null;
    this.status = "idle";
    this.paused = false;
    this.muted = false;
    this.withMic = false;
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
    this._interruptAt = null;
    this._spokenThisTurn = [];
    this._pendingReply = null;
    this._segEcho = null; // echo classification of the current recognition segment
    this._held = null;    // agent audio paused by the VAD, pending confirmation that the user is talking
    this._holdTimer = null;
    this._interruptAt = null;
    // Per-turn pipeline timings (performance.now() ms). See ui.onTurnMetrics.
    this._uttStartAt = null;   // first partial/final of the user's utterance (ASR streaming starts)
    this._lastFinalAt = null;  // last final ASR result (≈ user stopped speaking)
    this._timing = null;       // the turn being measured
    this._fillerTimer = null;
    this._lastFillerSeq = -10;
    this._lastFiller = null;
    this._backchannel = ""; // acknowledgement heard over the agent; may answer her question once she finishes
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
    this.withMic = withMic && this.stt.supported;
    if (this.withMic) {
      this.stt.setLocale(this.locale);
      this.stt.start();
      this.vad?.start();
    }
    this.tts.warm?.();
    await this._sendTurn("");
  }

  pause() {
    if (!this.active || this.paused) return;
    this.paused = true;
    this.stt.stop();
    this.vad?.stop();
    this._stopSpeaking();
    this._clearEos();
    this._setStatus("paused");
  }

  resume() {
    if (!this.paused || this.ended) return;
    this.paused = false;
    if (this.withMic && !this.muted) {
      this.stt.setLocale(this.locale);
      this.stt.start();
      this.vad?.start();
    }
    this._setStatus(this._streamDone ? "listening" : "thinking");
  }

  /** Mute: stop listening (STT + VAD) while the agent keeps talking; typing still works. Unmute listens again. */
  setMuted(muted) {
    if (!this.active || !this.withMic || this.muted === muted) return;
    this.muted = muted;
    this.orb.stream?.getAudioTracks().forEach((t) => (t.enabled = !muted));
    if (muted) {
      this.stt.stop();
      this.vad?.stop();
      this._clearEos();
      this._utterance = this._partial = "";
      this._uttStartAt = this._lastFinalAt = null;
    } else if (!this.paused) {
      this.stt.setLocale(this.locale);
      this.stt.start();
      this.vad?.start();
    }
  }

  end(reason = "user") {
    if (this.ended) return;
    this.ended = true;
    this.stt.stop();
    this.vad?.stop();
    this._stopSpeaking();
    this.tts.close?.();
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
    const ratio = words.filter((w) => this._recentAgentWords.has(w)).length / words.length;
    // With echo cancellation on both sides, short replies that repeat the agent's words ("pepperoni") are the user.
    const cancelled = this.stt.echoCancelled && this.tts.echoCancelled;
    const matches = cancelled ? words.length >= 4 && ratio >= 0.8 : ratio >= 0.6;
    if (this._segEcho === null) this._segEcho = this._agentAudible() && matches;
    else if (this._segEcho) this._segEcho = matches;
    return this._segEcho;
  }

  /** The agent is talking (or paused by the VAD pending confirmation of a real interruption). */
  _overAgent() {
    return this._agentAudible() || Boolean(this._held);
  }

  _agentAudible() {
    return Boolean(this._speakingNow) || this._queue.length > 0;
  }

  _onPartial(text) {
    if (this.paused || this.muted || this.ended || this._isEcho(text)) return;
    if (this._overAgent() && !this._utterance && isBackchannel(text)) {
      clearTimeout(this._staleTimer);
      this._staleTimer = setTimeout(() => this._onFinal(text), STALE_PARTIAL_MS);
      return;
    }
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
    if (this.paused || this.muted || this.ended || echo) return;
    if (this._overAgent() && !this._utterance && isBackchannel(text)) {
      clearTimeout(this._staleTimer);
      this._partial = "";
      this._backchannel = text;
      if (this._held) this._resumeHeld(); // the VAD paused her for an "okay": carry on right away
      return;
    }
    this._backchannel = "";
    this._uttStartAt ??= now();
    this._lastFinalAt = now();
    this._bargeIn();
    clearTimeout(this._staleTimer);
    this._partial = "";
    this._utterance = (this._utterance + " " + text).trim();
    this.ui.onUserPartial(this._utterance);
    clearTimeout(this._eosTimer);
    this._eosTimer = setTimeout(() => this._endpoint(), this.stt.endpointing ? STT_EOT_FALLBACK_MS : END_OF_SPEECH_MS);
  }

  /** The STT service says the user finished their turn (Deepgram speech_final / UtteranceEnd). */
  _onEndOfTurn() {
    if (this.paused || this.muted || this.ended) return;
    if (!this._utterance && this._partial && this._overAgent() && isBackchannel(this._partial)) return;
    if (!this._utterance && this._partial) this._onFinal(this._partial); // UtteranceEnd without a final
    if (this._utterance) this._endpoint();
  }

  _endpoint() {
    this._clearEos();
    const said = this._utterance;
    const asr = { speechStart: this._uttStartAt, asrFinal: this._lastFinalAt, endpoint: now() };
    this._utterance = "";
    this._partial = "";
    this._uttStartAt = this._lastFinalAt = null;
    if (said) this._sendTurn(said, asr);
  }

  _clearEos() {
    clearTimeout(this._eosTimer);
    clearTimeout(this._staleTimer);
  }

  _bargeIn() {
    if (!this._agentAudible() && !this._held) return;
    const held = this._held;
    if (this._timing && !this._timing.interruptedAt) this._timing.interruptedAt = held?.t ?? now();
    this._interrupted = true;
    this._interruptAt = held?.at ?? this.ui.callTime?.() ?? null;
    this._stopSpeaking();
    this.ui.onBargeIn?.({ at: this._interruptAt, heard: this._spokenThisTurn.join(" ") });
    this._finishTurnIfIdle(); // commit what was heard before the next user turn is recorded
    this._setStatus("listening");
  }

  /** The VAD heard sustained voice over the agent: stop playback now, confirm once words arrive. */
  _onVadSpeech() {
    if (this.paused || this.muted || this.ended || this._held || !this._speakingNow) return;
    this._held = { items: [this._speakingNow, ...this._queue], t: now(), at: this.ui.callTime?.() ?? null };
    this._queue = [];
    this._speakingNow = null;
    this.tts.cancel();
    this._holdTimer = setTimeout(() => this._resumeHeld(), FALSE_BARGE_MS);
    this._setStatus("listening");
  }

  _resumeHeld() {
    const held = this._held;
    this._held = null;
    if (!held || this.paused || this.ended) return;
    this._queue = [...held.items, ...this._queue];
    this.ui.onFalseInterruption?.();
    this._pump();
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

    this._timing = { seq, userText, ...asr, request: now(), tools: [], stt: this.stt.label, tts: this.tts.label };
    this.tts.warm?.();
    if (userText) {
      this.ui.onUserFinal(userText);
      this.history.push({ role: "user", content: userText });
    }
    this._backchannel = "";
    this._interrupted = false;
    this._interruptAt = null;
    this._spokenThisTurn = [];
    this._recentAgentWords = new Set();
    this._streamDone = false;
    this._pendingReply = null;
    this._setStatus("thinking");
    this.ui.onAgentTurnStart(seq);

    const body = { history: this.history.slice(0, userText ? -1 : undefined), state: this.token, user_text: userText };
    this._abort = new AbortController();
    this._armFiller(seq, userText);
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
        clearTimeout(this._fillerTimer);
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
        clearTimeout(this._fillerTimer);
        if (this._interrupted || this.paused || !this.tts.supported) {
          // Not spoken (user barged in / paused / no TTS): still show it so nothing is lost.
          if (!this._interrupted) this._showSentence(seq, ev);
          return;
        }
        if (this._held) {
          this._held.items.push({ seq, ...ev });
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

  /** Schedule a filler for a slow reply to the user's turn (see FILLERS at the top). */
  _armFiller(seq, userText) {
    clearTimeout(this._fillerTimer);
    if (!userText || !this.tts.supported || seq - this._lastFillerSeq <= 1) return;
    this._fillerTimer = setTimeout(() => {
      if (seq !== this._turnSeq || this._streamDone || this.paused || this.ended || this._interrupted) return;
      if (this._agentAudible() || this._held || this._spokenThisTurn.length) return;
      const options = FILLERS.filter((f) => f !== this._lastFiller);
      const text = options[Math.floor(Math.random() * options.length)];
      this._lastFillerSeq = seq;
      this._lastFiller = text;
      this._queue.push({ seq, text, locale: this.locale, filler: true });
      this._pump();
    }, FILLER_AFTER_MS);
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
    if (this._queue[0]) this.tts.prefetch?.(this._queue[0].text, this._queue[0].locale);
    norm(item.text).forEach((w) => this._recentAgentWords.add(w));
    this._setStatus("speaking");
    const t = this._timing?.seq === item.seq ? this._timing : null;
    await this.tts.speak(item.text, item.locale, {
      onStart: () => {
        if (t && item.filler) t.fillerAudio ??= now();
        else if (t) t.firstAudio ??= now();
        item.started = true;
        if (!item.shown) {
          item.shown = true; // a sentence resumed after a false interruption isn't shown twice
          this._showSentence(item.seq, item);
        }
      },
      onBoundary: () => this.orb.bumpSpeaker(),
    });
    if (t && !t.interruptedAt) t.audioEnd = now();
    if (this._speakingNow === item) this._speakingNow = null;
    if (this._queue.length) this._pump();
    else this._finishTurnIfIdle();
  }

  _stopSpeaking() {
    clearTimeout(this._holdTimer);
    clearTimeout(this._fillerTimer);
    this._held = null;
    this._queue = [];
    this._speakingNow = null;
    this.tts.cancel();
  }

  _finishTurnIfIdle() {
    if (!this._streamDone || this._agentAudible() || this._held) return;
    if (this._timing) {
      this._timing.done ??= now();
      this.ui.onTurnMetrics?.(this._timing);
      this._timing = null;
    }
    if (this._pendingReply !== null || this._spokenThisTurn.length) {
      // History records what the user actually heard (barge-in truncates it).
      const spoken = this._spokenThisTurn.join(" ").trim();
      const heard = this._interrupted
        ? spoken && `${spoken} … [interrupted by user${this._interruptAt ? ` at ${this._interruptAt}` : ""}]`
        : this._pendingReply || spoken;
      if (heard?.trim()) this.history.push({ role: "assistant", content: heard.trim() });
      this._pendingReply = null;
      this._spokenThisTurn = [];
    }
    if (this.state?.ended && !this.ended) {
      this.end(this.state.end_reason || "completed");
      return;
    }
    if (!this.paused && !this.ended) this._setStatus("listening");
    const ack = this._backchannel;
    this._backchannel = "";
    const asked = this.history.at(-1)?.role === "assistant" && this.history.at(-1).content.trim().endsWith("?");
    if (ack && asked && !this.paused && !this.ended && !this._utterance) this._sendTurn(ack);
  }

  _setStatus(status) {
    this.status = status;
    this.orb.setMode(this.paused ? "paused" : status);
    this.ui.onStatus(status);
  }
}
