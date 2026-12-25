// Voice activity detector on the (echo-cancelled) mic signal, used only for barge-in.
// Fires onSpeech when sustained *human voice* is heard while the agent is playing audio, ~200 ms after the
// user starts talking, instead of waiting for the first transcript.
//
// A frame counts as voice only if both hold (when the Silero speech model is loaded, it replaces the pitch
// check in 2 and the noise floor is relaxed, since the model itself rejects fans, AC, traffic and typing):
//   1. Loud enough: above the background-noise floor (the quietest level of the last ~2 s, so steady
//      sounds such as a fan or AC become "background" within moments) and above the agent's residual echo.
//      Echo is judged against what the agent is playing *right now* (the speaker level, when the TTS exposes
//      it): the mic must be ECHO_MARGIN x louder than the learned echo ratio times the speaker level. Natalie's
//      own voice leaking through the echo canceller is human and pitched, so without this reference her louder
//      syllables would interrupt her (worse with background noise, which weakens the browser's echo canceller).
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
const SPK_WINDOW = 15;        // frames (~300 ms) of speaker level kept: covers output latency and room reverb
const ECHO_MARGIN = 3;        // user voice must be ~10 dB above the predicted echo
const ERL_INIT = 0.5;         // starting mic/speaker echo ratio (pessimistic); learned within ~1 s of playback
const MIN_SPK = 0.005;        // below this the agent is effectively silent; nothing to learn
const SPEECH_ON = 0.5;        // Silero probability that starts a speech run...
const SPEECH_KEEP = 0.35;     // ...and keeps it going (hysteresis, Silero's recommended pair)
const ABOVE_FLOOR_ML = 1.5;   // with the model deciding speech vs noise, only a light loudness gate is needed

/** Fast local barge-in detector: fires onSpeech after ~200 ms of sustained human voice while the agent is
 * talking. Detects voice, not words (the STT service does the words). */
export class VoiceActivityDetector {
  constructor({ getAnalyser, isAgentPlaying, onSpeech, getSpeakerLevel = null, speechModel = null, minSpeechMs = 200, now = () => performance.now() }) {
    this.getAnalyser = getAnalyser;
    this.speechModel = speechModel; // { start(), stop(), probability: number | null }
    this.getSpeakerLevel = getSpeakerLevel;
    this._spk = [];
    this._erl = ERL_INIT; // echo return ratio (mic level / speaker level); a property of the room, kept for the call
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
    this.speechModel?.start();
    this._timer = setInterval(() => this._tick(), FRAME_MS);
  }

  stop() {
    this.speechModel?.stop();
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

  /** Loudest speaker output of the last ~300 ms: the echo reaching the mic lags the output and rings on. */
  get speakerEnvelope() {
    return this._spk.length ? Math.max(...this._spk) : 0;
  }

  /** Mic level the agent's own echo can explain. With a speaker reference it follows her loudness frame by frame;
   * without one (e.g. an <audio> element) it falls back to the level learned at the start of playback. */
  _echoLimit() {
    if (!this._hasRef) return this._echo * 2.5;
    return ECHO_MARGIN * this._erl * this.speakerEnvelope;
  }

  /** Track the echo ratio: rise quickly toward louder echo (but never toward a likely barge-in), decay slowly. */
  _learnErl(lvl, floor, notUser) {
    const spk = this.speakerEnvelope;
    if (spk < MIN_SPK) return;
    const ratio = Math.max(0, lvl - floor) / spk;
    if (ratio > this._erl) {
      if (notUser) this._erl += (ratio - this._erl) * 0.3;
    } else {
      this._erl += (ratio - this._erl) * 0.03;
    }
    this._erl = Math.min(Math.max(this._erl, 0.005), 2);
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

    const spk = this.getSpeakerLevel?.();
    const hasRef = typeof spk === "number" && Number.isFinite(spk);
    if (hasRef) {
      this._spk.push(spk);
      if (this._spk.length > SPK_WINDOW) this._spk.shift();
    }
    this._hasRef = hasRef;

    // First 250 ms of playback: learn the residual echo level, never trigger.
    if (playing && t - this._playingSince < 250) {
      if (hasRef) this._learnErl(lvl, floor, true);
      this._echo += (Math.max(lvl, this._echo) - this._echo) * 0.3;
      this._run = 0;
      return;
    }
    const echoLimit = playing ? this._echoLimit(lvl, floor) : 0;
    const prob = this.speechModel?.probability ?? null;
    const threshold = Math.max(MIN_LEVEL, floor * (prob === null ? ABOVE_FLOOR : ABOVE_FLOOR_ML), echoLimit);
    const voice = lvl > threshold && (prob === null
      ? this._voiced(analyser.context?.sampleRate || 48000)
      : prob >= (this._run > 0 ? SPEECH_KEEP : SPEECH_ON));
    if (voice) {
      this._run += FRAME_MS;
      this._gap = 0;
    } else {
      if (this._run > 0 && ++this._gap <= MAX_GAP_FRAMES) this._run += FRAME_MS;
      else this._run = 0;
      if (playing && lvl <= threshold) this._echo += (lvl - this._echo) * 0.05;
      if (playing && this._hasRef) this._learnErl(lvl, floor, lvl <= threshold);
    }
    if (this._run === 0) this._fired = false;
    if (this._run >= this.minSpeechMs && !this._fired && playing) {
      this._fired = true;
      this.onSpeech();
    }
  }
}
