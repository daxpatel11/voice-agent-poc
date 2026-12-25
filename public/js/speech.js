// SpeechProvider implementations. Swap these for a hosted STT/TTS service later without touching voice.js.
//
// STT interface:  start(), stop(), setLocale(locale), onPartial(text), onFinal(text), onError(code), supported, label
//                 optional: onEndOfTurn() + endpointing=true (the service detects end of turn), echoCancelled
// TTS interface:  speak(text, locale, {onStart, onBoundary}) -> Promise<"done"|"cancelled">, cancel(), supported, label
//                 optional: prefetch(text), warm(), close(), echoCancelled (output is removed from the mic signal)

import { DeepgramSTT, DeepgramTTS, ElevenLabsTTS } from "./streaming.js";

const SpeechRecognitionImpl = window.SpeechRecognition || window.webkitSpeechRecognition;

/** Speech-to-text using the browser's built-in Web Speech API (free, no key). Fallback when no Deepgram key. */
export class WebSpeechSTT {
  constructor({ locale = "en-US" } = {}) {
    this.locale = locale;
    this.supported = Boolean(SpeechRecognitionImpl);
    this.onPartial = () => {};
    this.onFinal = () => {};
    this.onError = () => {};
    this._want = false;
    this._rec = null;
    this._restartTimer = null;
  }

  get label() { return "Browser"; }

  start() {
    if (!this.supported) return;
    this._want = true;
    this._spawn();
  }

  stop() {
    this._want = false;
    clearTimeout(this._restartTimer);
    if (this._rec) {
      try { this._rec.abort(); } catch { /* already stopped */ }
    }
  }

  setLocale(locale) {
    if (locale === this.locale) return;
    this.locale = locale;
    if (this._want && this._rec) {
      try { this._rec.abort(); } catch { /* restarts via onend */ }
    }
  }

  _spawn() {
    if (!this._want || this._rec) return;
    const rec = new SpeechRecognitionImpl();
    rec.lang = this.locale;
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    rec.onresult = (e) => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        const text = r[0].transcript;
        if (r.isFinal) this.onFinal(text.trim());
        else interim += text;
      }
      if (interim.trim()) this.onPartial(interim.trim());
    };
    rec.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;
      this.onError(e.error);
      if (e.error === "not-allowed" || e.error === "service-not-allowed") this._want = false;
    };
    rec.onend = () => {
      this._rec = null;
      // Chrome ends recognition after silence or ~60s; keep listening while the call is active.
      if (this._want) this._restartTimer = setTimeout(() => this._spawn(), 150);
    };
    this._rec = rec;
    try {
      rec.start();
    } catch {
      this._rec = null;
      this._restartTimer = setTimeout(() => this._spawn(), 300);
    }
  }
}

/** Text-to-speech using the browser's built-in speechSynthesis (free, robotic). Fallback voice. */
export class BrowserTTS {
  constructor() {
    this.supported = "speechSynthesis" in window;
    this._voices = [];
    this._gen = 0;
    if (this.supported) {
      const load = () => (this._voices = window.speechSynthesis.getVoices());
      load();
      window.speechSynthesis.addEventListener?.("voiceschanged", load);
    }
  }

  get label() { return "Browser"; }

  _pickVoice(locale) {
    const lang = locale.split("-")[0];
    const byLocale = this._voices.filter((v) => v.lang.replace("_", "-") === locale);
    const byLang = this._voices.filter((v) => v.lang.toLowerCase().startsWith(lang));
    const pool = byLocale.length ? byLocale : byLang;
    // Prefer natural/neural female voices (closest to the persona), then any.
    const score = (v) =>
      (/natural|neural|online|premium|enhanced/i.test(v.name) ? 4 : 0) +
      (/female|samantha|ava|allison|aria|jenny|zira|google us/i.test(v.name) ? 2 : 0) +
      (v.localService ? 0 : 1);
    return pool.sort((a, b) => score(b) - score(a))[0] || null;
  }

  speak(text, locale, { onStart, onBoundary } = {}) {
    if (!this.supported) {
      onStart?.();
      return Promise.resolve("done");
    }
    const gen = this._gen;
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = locale;
      const voice = this._pickVoice(locale);
      if (voice) u.voice = voice;
      u.rate = 1.05;
      let settled = false;
      const finish = (how) => {
        if (settled) return;
        settled = true;
        clearInterval(watchdog);
        resolve(gen === this._gen ? how : "cancelled");
      };
      u.onstart = () => onStart?.();
      u.onboundary = () => onBoundary?.();
      u.onend = () => finish("done");
      u.onerror = (e) => finish(e.error === "interrupted" || e.error === "canceled" ? "cancelled" : "done");
      // Chrome occasionally never fires onend; don't let the call hang.
      const started = Date.now();
      const maxMs = 4000 + text.length * 120;
      const watchdog = setInterval(() => {
        if (gen !== this._gen) finish("cancelled");
        else if (Date.now() - started > maxMs && !window.speechSynthesis.speaking) finish("done");
      }, 250);
      window.speechSynthesis.speak(u);
    });
  }

  cancel() {
    this._gen++;
    if (this.supported) window.speechSynthesis.cancel();
  }
}

// Natural voice: OpenAI text-to-speech via the app's /api/tts proxy (one request per sentence).
// Sentences are prefetched as they stream in, so audio for sentence 2 is ready when sentence 1 ends.
// Any failure (bad key, quota, network) falls back to the browser voice for the rest of the call.
/** Text-to-speech via our server's /api/tts proxy to OpenAI voices; falls back to BrowserTTS on error. */
export class OpenAITTS {
  constructor({ voice, getHeaders = () => ({}), fallback = new BrowserTTS(), onFallback = () => {} }) {
    this.voice = voice;
    this.getHeaders = getHeaders;
    this.fallback = fallback;
    this.onFallback = onFallback;
    this.supported = true;
    this.failed = false;
    this._gen = 0;
    this._ctrl = new AbortController();
    this._cache = new Map();
    this._audio = null;
    this._stopAudio = null;
  }

  get label() { return this.failed ? "Browser" : "OpenAI"; }
  get echoCancelled() { return !this.failed; }

  prefetch(text) {
    if (this.failed || this._cache.has(text)) return;
    const p = this._fetch(text);
    p.catch(() => {}); // handled when spoken
    this._cache.set(text, p);
  }

  async _fetch(text) {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...this.getHeaders() },
      body: JSON.stringify({ text, voice: this.voice }),
      signal: this._ctrl.signal,
    });
    if (!res.ok) {
      let detail = `${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
      throw new Error(detail);
    }
    return res.blob();
  }

  async speak(text, locale, opts = {}) {
    if (this.failed) return this.fallback.speak(text, locale, opts);
    const gen = this._gen;
    let blob;
    try {
      blob = await (this._cache.get(text) || this._fetch(text));
    } catch (err) {
      if (gen !== this._gen || err.name === "AbortError") return "cancelled";
      this.failed = true;
      this.onFallback(err.message);
      return this.fallback.speak(text, locale, opts);
    } finally {
      this._cache.delete(text);
    }
    if (gen !== this._gen) return "cancelled";
    return new Promise((resolve) => {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      this._audio = audio;
      let pulse = null;
      const finish = (how) => {
        clearInterval(pulse);
        URL.revokeObjectURL(url);
        if (this._audio === audio) this._audio = this._stopAudio = null;
        resolve(how);
      };
      this._stopAudio = () => { audio.pause(); finish("cancelled"); };
      audio.onplaying = () => {
        opts.onStart?.();
        pulse = setInterval(() => opts.onBoundary?.(), 160); // drive the orb while audio plays
      };
      audio.onended = () => finish("done");
      audio.onerror = () => finish("done");
      audio.play().catch(() => {
        // Autoplay blocked or decode error: speak this sentence with the browser voice instead.
        clearInterval(pulse);
        URL.revokeObjectURL(url);
        this._audio = this._stopAudio = null;
        this.fallback.speak(text, locale, opts).then(resolve);
      });
    });
  }

  cancel() {
    this._gen++;
    this._ctrl.abort();
    this._ctrl = new AbortController();
    this._cache.clear();
    this._stopAudio?.();
    this.fallback.cancel();
  }
}

/**
 * voice: "browser", an OpenAI voice id (only when an OpenAI key is available), "el:<ElevenLabs voice id>"
 *        or "dg:<Deepgram Aura-2 model>" (uses the Deepgram key).
 * stt:   "browser" or "deepgram" (needs deepgramKey and getStream, the echo-cancelled mic stream).
 */
export function createSpeechProviders(
  locale,
  { voice = "browser", getHeaders, onFallback, stt = "browser", deepgramKey, elevenKey, getStream, onSttFallback } = {},
) {
  let tts;
  if (voice?.startsWith("el:") && elevenKey) {
    tts = new ElevenLabsTTS({ apiKey: elevenKey, voiceId: voice.slice(3), fallback: new BrowserTTS(), onFallback });
  } else if (voice?.startsWith("dg:") && deepgramKey) {
    tts = new DeepgramTTS({ apiKey: deepgramKey, voiceId: voice.slice(3), fallback: new BrowserTTS(), onFallback });
  } else if (voice && voice !== "browser" && !/^(el|dg):/.test(voice)) {
    tts = new OpenAITTS({ voice, getHeaders, onFallback });
  } else {
    tts = new BrowserTTS();
  }
  const sttProvider =
    stt === "deepgram" && deepgramKey
      ? new DeepgramSTT({ locale, apiKey: deepgramKey, getStream, fallback: new WebSpeechSTT({ locale }), onFallback: onSttFallback })
      : new WebSpeechSTT({ locale });
  return { stt: sttProvider, tts };
}
