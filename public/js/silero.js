// Silero VAD v5 (MIT, ~2 MB) running in the browser on onnxruntime-web (MIT, WASM, single thread).
// Scores each 32 ms of 16 kHz mic audio as speech (0..1). It is trained on thousands of hours of speech and noise,
// so fans, AC, traffic, typing and claps score low even when they are loud or have a hum "pitch".
// Both files are vendored under public/vendor (no CDN at runtime). Inference is ~1 ms per frame.

const VENDOR = new URL("../vendor/", import.meta.url);
const SAMPLE_RATE = 16000;
const FRAME = 512;    // 32 ms, what the v5 model expects at 16 kHz
const CONTEXT = 64;   // v5 needs the last 64 samples of the previous frame prepended
const STALE_MS = 200; // no fresh score for this long: report "unknown" so the caller falls back

let loading = null;

/** Load onnxruntime-web and the model once per page; resolves to { ort, session } or rejects. */
export function loadSilero() {
  loading ??= (async () => {
    const ort = await import(new URL("ort/ort.wasm.min.mjs", VENDOR).href);
    ort.env.wasm.wasmPaths = new URL("ort/", VENDOR).href;
    ort.env.wasm.numThreads = 1; // threads need cross-origin isolation; one thread is plenty for this model
    ort.env.logLevel = "error";
    const session = await ort.InferenceSession.create(new URL("silero/silero_vad_v5.onnx", VENDOR).href, {
      executionProviders: ["wasm"],
    });
    return { ort, session };
  })();
  loading.catch(() => (loading = null)); // allow a retry on the next call
  return loading;
}

/** Stateful scorer for one audio stream: feed 512-sample frames in order, get a speech probability each. */
export class SileroModel {
  constructor({ ort, session }) {
    this.ort = ort;
    this.session = session;
    this._sr = new ort.Tensor("int64", BigInt64Array.from([BigInt(SAMPLE_RATE)]), []);
    this.reset();
  }

  reset() {
    this._state = new Float32Array(2 * 128);
    this._input = new Float32Array(CONTEXT + FRAME);
  }

  /** frame: Float32Array(512) at 16 kHz. Returns the speech probability 0..1. */
  async score(frame) {
    const x = this._input;
    x.copyWithin(0, FRAME, FRAME + CONTEXT); // keep the tail of the previous frame as context
    x.set(frame, CONTEXT);
    const { ort } = this;
    const out = await this.session.run({
      input: new ort.Tensor("float32", x.slice(), [1, CONTEXT + FRAME]),
      state: new ort.Tensor("float32", this._state, [2, 1, 128]),
      sr: this._sr,
    });
    this._state = out.stateN.data.slice();
    return out.output.data[0];
  }
}

/** Runs Silero on the live (echo-cancelled) mic stream while started; `probability` is the latest score,
 * or null until the model is loaded / if it failed (callers then use their rule-based check). */
export class SileroStream {
  constructor({ getStream, now = () => performance.now() }) {
    this.getStream = getStream;
    this.now = now;
    this._p = null;
    this._at = 0;
    this._gen = 0;
    this._ctx = null;
    this._model = null;
    this._busy = false;
    this._next = null;
    this.failed = false;
  }

  get probability() {
    return this._p !== null && this.now() - this._at < STALE_MS ? this._p : null;
  }

  async start() {
    this.stop();
    const gen = ++this._gen;
    const stream = this.getStream?.();
    if (!stream || this.failed) return;
    try {
      const loaded = await loadSilero();
      if (gen !== this._gen) return;
      this._model ??= new SileroModel(loaded);
      this._model.reset();
      const ctx = new AudioContext({ sampleRate: SAMPLE_RATE }); // the browser resamples the mic for us
      await ctx.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
      if (gen !== this._gen) return ctx.close();
      this._ctx = ctx;
      const node = new AudioWorkletNode(ctx, "pcm16", { processorOptions: { factor: 1, frameSamples: FRAME } });
      node.port.onmessage = (e) => this._onFrame(new Int16Array(e.data));
      const mute = ctx.createGain();
      mute.gain.value = 0;
      ctx.createMediaStreamSource(stream).connect(node);
      node.connect(mute).connect(ctx.destination);
    } catch (err) {
      this.failed = true;
      console.warn("Silero VAD unavailable, using the rule-based voice check:", err?.message || err);
    }
  }

  stop() {
    this._gen++;
    this._ctx?.close().catch(() => {});
    this._ctx = null;
    this._p = null;
    this._next = null;
  }

  _onFrame(pcm) {
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    this._next = f; // if inference ever falls behind, skip to the newest frame
    if (!this._busy) this._drain(this._gen);
  }

  async _drain(gen) {
    this._busy = true;
    while (this._next && gen === this._gen) {
      const f = this._next;
      this._next = null;
      try {
        const p = await this._model.score(f);
        if (gen !== this._gen) break;
        this._p = p;
        this._at = this.now();
      } catch {
        this.failed = true;
        this._p = null;
        break;
      }
    }
    this._busy = false;
  }
}
