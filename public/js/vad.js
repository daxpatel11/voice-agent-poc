// Energy-based voice activity detector on the (echo-cancelled) mic signal, used only for barge-in.
// Fires onSpeech when sustained voice is heard while the agent is playing audio, ~200 ms after the user
// starts talking, instead of waiting for the first transcript. The threshold adapts to background noise
// and to any residual echo of the agent's own voice.

const FRAME_MS = 20;

/** Fast local barge-in detector: watches mic loudness and fires onSpeech after ~200 ms of
 * sustained voice while the agent is talking. Detects sound only, not words (Deepgram does the words). */
export class VoiceActivityDetector {
  constructor({ getAnalyser, isAgentPlaying, onSpeech, minSpeechMs = 200, now = () => performance.now() }) {
    this.getAnalyser = getAnalyser;
    this.isAgentPlaying = isAgentPlaying;
    this.onSpeech = onSpeech;
    this.minSpeechMs = minSpeechMs;
    this.now = now;
    this._data = null;
    this._noise = 0.01;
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

  _level(analyser) {
    if (!this._data || this._data.length !== analyser.fftSize) this._data = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(this._data);
    let sum = 0;
    for (const x of this._data) sum += x * x;
    return Math.sqrt(sum / this._data.length);
  }

  _tick() {
    const analyser = this.getAnalyser();
    if (!analyser) return;
    const lvl = this._level(analyser);
    const playing = this.isAgentPlaying();
    const t = this.now();
    if (playing && !this._wasPlaying) {
      this._echo = this._noise;
      this._playingSince = t;
    }
    this._wasPlaying = playing;

    // First 250 ms of playback: learn the residual echo level, never trigger.
    if (playing && t - this._playingSince < 250) {
      this._echo += (Math.max(lvl, this._echo) - this._echo) * 0.3;
      this._run = 0;
      return;
    }
    const threshold = Math.max(0.015, this._noise * 3, playing ? this._echo * 2.5 : 0);
    if (lvl > threshold) {
      this._run += FRAME_MS;
      this._gap = 0;
    } else {
      if (this._run > 0 && ++this._gap <= 2) this._run += FRAME_MS; // tolerate short dips between syllables
      else this._run = 0;
      if (playing) this._echo += (lvl - this._echo) * 0.05;
      else this._noise = Math.min(0.05, Math.max(0.002, this._noise + (lvl - this._noise) * 0.05));
    }
    if (this._run === 0) this._fired = false;
    if (this._run >= this.minSpeechMs && !this._fired && playing) {
      this._fired = true;
      this.onSpeech();
    }
  }
}
