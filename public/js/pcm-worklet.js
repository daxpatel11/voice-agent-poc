// AudioWorklet: mic Float32 -> 16-bit PCM, downsampled by an integer factor, posted in ~40 ms frames.
/** Runs on the audio thread: converts mic audio to 16-bit PCM at 16 kHz in ~40 ms frames for Deepgram. */
class Pcm16Processor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions || {};
    this.factor = o.factor || 1;
    this.frame = o.frameSamples || 640;
    this.buf = new Int16Array(this.frame);
    this.n = 0;
    this.acc = 0;
    this.k = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i];
      if (++this.k < this.factor) continue;
      const s = Math.max(-1, Math.min(1, this.acc / this.factor));
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      this.acc = 0;
      this.k = 0;
      if (this.n === this.frame) {
        this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
        this.buf = new Int16Array(this.frame);
        this.n = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm16", Pcm16Processor);
