// Animated orb driven by mic level (user) and a synthetic speaker level (agent TTS).
// Browser speechSynthesis doesn't expose its audio, so speaker level is simulated from word boundaries.

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/** Animated orb in the middle panel: grows and glows with mic level (user) and speaker level (agent). */
export class Orb {
  constructor(el) {
    this.el = el;
    this.mode = "idle"; // idle | listening | thinking | speaking | paused
    this.mic = 0;
    this.speaker = 0;
    this._level = 0;
    this._analyser = null;
    this._data = null;
    this._stream = null;
    this._ctx = null;
    requestAnimationFrame(this._tick);
  }

  async attachMic() {
    try {
      this._stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      return err; // caller decides (text-only mode)
    }
    this._ctx = new (window.AudioContext || window.webkitAudioContext)();
    const src = this._ctx.createMediaStreamSource(this._stream);
    this._analyser = this._ctx.createAnalyser();
    this._analyser.fftSize = 2048; // ~43 ms: long enough for the VAD to see a low-pitched voice repeat
    this._data = new Uint8Array(this._analyser.fftSize);
    src.connect(this._analyser);
    return null;
  }

  detachMic() {
    this._stream?.getTracks().forEach((t) => t.stop());
    this._ctx?.close();
    this._stream = this._ctx = this._analyser = null;
  }

  /** Analyser on the echo-cancelled mic stream (null when no mic). */
  get analyser() {
    return this._analyser;
  }

  /** The echo-cancelled mic stream, shared with streaming speech recognition. */
  get stream() {
    return this._stream;
  }

  setMode(mode) {
    this.mode = mode;
    this.el.dataset.mode = mode;
  }

  bumpSpeaker() {
    this.speaker = Math.min(1, this.speaker + 0.55);
  }

  _readMic() {
    if (!this._analyser) return 0;
    this._analyser.getByteTimeDomainData(this._data);
    let sum = 0;
    for (const v of this._data) {
      const x = (v - 128) / 128;
      sum += x * x;
    }
    return Math.min(1, Math.sqrt(sum / this._data.length) * 6);
  }

  _tick = (t) => {
    this.mic = this._readMic();
    this.speaker *= 0.9;
    let target = 0;
    if (this.mode === "listening") target = this.mic;
    else if (this.mode === "speaking") target = 0.25 + this.speaker * 0.5 + Math.sin(t / 140) * 0.08;
    else if (this.mode === "thinking") target = 0.12 + Math.sin(t / 300) * 0.06;
    this._level += (target - this._level) * 0.25;
    const level = reducedMotion.matches ? 0 : Math.max(0, this._level);
    this.el.style.setProperty("--level", level.toFixed(3));
    requestAnimationFrame(this._tick);
  };
}
