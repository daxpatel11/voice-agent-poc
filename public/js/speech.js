// SpeechProvider implementations. Swap these for a hosted STT/TTS service later without touching voice.js.
//
// STT interface:  start(), stop(), setLocale(locale), onPartial(text), onFinal(text), onError(code), supported
// TTS interface:  speak(text, locale, {onStart, onBoundary}) -> Promise<"done"|"cancelled">, cancel(), supported

const SpeechRecognitionImpl = window.SpeechRecognition || window.webkitSpeechRecognition;

export class WebSpeechSTT {
  constructor({ locale = "en-IN" } = {}) {
    this.locale = locale;
    this.supported = Boolean(SpeechRecognitionImpl);
    this.onPartial = () => {};
    this.onFinal = () => {};
    this.onError = () => {};
    this._want = false;
    this._rec = null;
    this._restartTimer = null;
  }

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

  _pickVoice(locale) {
    const lang = locale.split("-")[0];
    const byLocale = this._voices.filter((v) => v.lang.replace("_", "-") === locale);
    const byLang = this._voices.filter((v) => v.lang.toLowerCase().startsWith(lang));
    const pool = byLocale.length ? byLocale : byLang;
    // Prefer natural/neural female voices (closest to the persona), then any.
    const score = (v) =>
      (/natural|neural|online|premium|enhanced/i.test(v.name) ? 4 : 0) +
      (/female|swara|neerja|heera|veena|lekha|kalpana|google/i.test(v.name) ? 2 : 0) +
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

export function createSpeechProviders(locale) {
  return { stt: new WebSpeechSTT({ locale }), tts: new BrowserTTS() };
}
