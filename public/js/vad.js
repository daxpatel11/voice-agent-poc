// Voice activity detector on the (echo-cancelled) mic signal, used only for barge-in.
// Fires onSpeech when sustained *human voice* is heard while the agent is playing audio, ~200 ms after the
// user starts talking, instead of waiting for the first transcript.
//
// A frame counts as voice only if both hold:
//   1. Loud enough: above the background-noise floor (the quietest level of the last ~2 s, so steady
//      sounds such as a fan or AC become "background" within moments) and above the agent's residual echo.
//   2. Voiced: the waveform repeats at a human pitch (60-400 Hz), measured by autocorrelation. Fans, clicks,
//      claps, typing and door bangs are noise-like or too short, so they don't qualify.
// Limits: other people talking (or a TV) is still human voice; only speaker identification or headphones fix that.

const FRAME_MS = 20;
const FLOOR_WINDOW = 100;     // frames (~2 s) for the rolling-minimum noise floor
const ABOVE_FLOOR = 2.5;      // voice must be ~8 dB above the background
const MIN_LEVEL = 0.01;       // absolute floor for a near-silent room
const VOICED_CORR = 0.45;     // normalized autocorrelation peak that counts as periodic (voiced)
const MAX_GAP_FRAMES = 4;     // unvoiced consonants / short dips tolerated inside a run (80 ms)
const PITCH_MIN_HZ = 60;
const PITCH_MAX_HZ = 400;
const TARGET_RATE = 16000;    // the pitch check downsamples to ~16 kHz to keep CPU low

/** Fast local barge-in detector: fires onSpeech after ~200 ms of sustained human voice while the agent is
 * talking. Detects voice, not words (the STT service does the words). */
export class VoiceActivityDetector {
  constructor({ getAnalyser, isAgentPlaying, onSpeech, minSpeechMs = 200, now = () => performance.now() }) {
    this.getAnalyser = getAnalyser;
    this.isAgentPlaying = isAgentPlaying;
    this.onSpeech = onSpeech;
    this.minSpeechMs = minSpeechMs;
    this.now = now;
    this._data = null;
    this._dec = null;
    this._levels = [];
    this._echo = 0.01;
    this._run = 0;
    this._gap = 0;
    this._fired = false;
    this._wasPlaying = false;
    this._playingSince = 0;
    this._timer = null;
  }

  start() {
    this.stop();
    this._timer = setInterval(() => this._tick(), FRAME_MS);
  }

  stop() {
    clearInterval(this._timer);
    this._timer = null;
  }

  /** Background noise: the quietest frame of the last ~2 s. Steady noise is always present, so it sets the floor; speech has pauses, so it doesn't. */
  get noiseFloor() {
    return this._levels.length ? Math.min(...this._levels) : MIN_LEVEL;
  }

  _read(analyser) {
    if (!this._data || this._data.length !== analyser.fftSize) this._data = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(this._data);
    let sum = 0;
    for (const x of this._data) sum += x * x;
    return Math.sqrt(sum / this._data.length);
  }

  /** True if the frame repeats at a human pitch. Returns true when the window is too short to tell (energy decides). */
  _voiced(sampleRate) {
    const data = this._data;
    const step = Math.max(1, Math.round(sampleRate / TARGET_RATE));
    const n = Math.floor(data.length / step);
    const rate = sampleRate / step;
    const minLag = Math.floor(rate / PITCH_MAX_HZ);
    const maxLag = Math.min(Math.ceil(rate / PITCH_MIN_HZ), Math.floor(n / 2));
    if (maxLag <= minLag) return true;
    if (!this._dec || this._dec.length !== n) this._dec = new Float32Array(n);
    const x = this._dec;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i] = data[i * step];
    mean /= n;
    let energy = 0;
    for (let i = 0; i < n; i++) energy += (x[i] -= mean) * x[i];
    if (energy <= 0) return false;
    let best = 0;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let c = 0;
      for (let i = 0; i < n - lag; i++) c += x[i] * x[i + lag];
      best = Math.max(best, (c / energy) * (n / (n - lag)));
    }
    return best >= VOICED_CORR;
  }

  _tick() {
    const analyser = this.getAnalyser();
    if (!analyser) return;
    const lvl = this._read(analyser);
    const playing = this.isAgentPlaying();
    const t = this.now();
    this._levels.push(lvl);
    if (this._levels.length > FLOOR_WINDOW) this._levels.shift();
    const floor = this.noiseFloor;
    if (playing && !this._wasPlaying) {
      this._echo = floor;
      this._playingSince = t;
    }
    this._wasPlaying = playing;

    // First 250 ms of playback: learn the residual echo level, never trigger.
    if (playing && t - this._playingSince < 250) {
      this._echo += (Math.max(lvl, this._echo) - this._echo) * 0.3;
      this._run = 0;
      return;
    }
    const threshold = Math.max(MIN_LEVEL, floor * ABOVE_FLOOR, playing ? this._echo * 2.5 : 0);
    const voice = lvl > threshold && this._voiced(analyser.context?.sampleRate || 48000);
    if (voice) {
      this._run += FRAME_MS;
      this._gap = 0;
    } else {
      if (this._run > 0 && ++this._gap <= MAX_GAP_FRAMES) this._run += FRAME_MS;
      else this._run = 0;
      if (playing && lvl <= threshold) this._echo += (lvl - this._echo) * 0.05;
    }
    if (this._run === 0) this._fired = false;
    if (this._run >= this.minSpeechMs && !this._fired && playing) {
      this._fired = true;
      this.onSpeech();
    }
  }
}
