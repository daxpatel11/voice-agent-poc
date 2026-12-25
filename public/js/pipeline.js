// Turn pipeline view: one bar per turn, all turns on a shared seconds axis, built from real measured timings.
//   ASR (streaming partials while the user speaks) → endpoint (silence wait) → LLM rounds (first-token tick)
//   and tool calls → TTS (first audio → last audio; light-blue marker = first audio heard).
//   TTS is drawn on the lower part of the bar so the LLM's streaming tail stays visible above it.
// "Batch" is what first audio would have been if we waited for the full LLM reply before speaking.

const fmt = (ms) => (ms == null || Number.isNaN(ms) ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export function analyzeTurn(t) {
  const origin = t.speechStart ?? t.request;
  const rel = (x) => (x == null ? null : x - origin);
  const heardFrom = t.asrFinal ?? t.request; // the moment the user's turn was complete (last word recognized / typed send)
  const segs = { asr: [], llm: [], tts: [] };

  if (t.speechStart != null && t.asrFinal != null) {
    segs.asr.push({ cls: "seg-asr", label: "ASR", from: rel(t.speechStart), to: rel(t.asrFinal), tip: "Speech recognition, streaming partials while you speak" });
    segs.asr.push({ cls: "seg-endpoint", label: "endpoint", from: rel(t.asrFinal), to: rel(t.endpoint), tip: "End-of-speech detection: silence wait before sending" });
  }
  if (t.endpoint != null && t.request - t.endpoint > 20) {
    segs.asr.push({ cls: "seg-wait", label: "wait", from: rel(t.endpoint), to: rel(t.request), tip: "Waiting for the previous reply's stream to finish" });
  }

  const spans = t.server?.spans || [];
  if (spans.length) {
    for (const s of spans) {
      const seg = { from: rel(t.request + s.start_ms), to: rel(t.request + (s.end_ms ?? s.start_ms)) };
      if (s.kind === "llm") {
        const tick = s.first_token_ms != null ? rel(t.request + s.first_token_ms) : null;
        const calls = s.tool_calls?.length ? ` → calls ${s.tool_calls.join(", ")}` : "";
        segs.llm.push({ ...seg, cls: s.error ? "seg-error" : "seg-llm", label: "LLM", tick, tip: `${s.name}: first token ${fmt(s.first_token_ms != null ? s.first_token_ms - s.start_ms : null)}, total ${fmt((s.end_ms ?? s.start_ms) - s.start_ms)}${calls}` });
      } else if (s.kind === "tool") {
        segs.llm.push({ ...seg, cls: "seg-tool", label: s.name, tip: `Tool ${s.name}: ${fmt(s.end_ms - s.start_ms)} (fake data)` });
      } else {
        segs.llm.push({ ...seg, cls: "seg-guard", label: "guardrail", tip: s.name });
      }
    }
  } else if (t.done != null) {
    segs.llm.push({ cls: "seg-llm", label: "LLM", from: rel(t.request), to: rel(t.done), tip: "Request → reply complete" });
  }

  const audioStop = t.interruptedAt ?? t.audioEnd;
  if (t.firstAudio != null && audioStop != null) {
    segs.tts.push({ cls: "seg-tts", label: t.interruptedAt ? "TTS (interrupted by user)" : "TTS", from: rel(t.firstAudio), to: rel(audioStop), tip: "Speaking, sentence by sentence as they stream in" });
  }

  const firstAudio = t.firstAudio != null ? t.firstAudio - heardFrom : null;
  const ttsStartDelay = t.firstAudio != null && t.firstSentence != null ? Math.max(0, t.firstAudio - t.firstSentence) : 0;
  const batch = t.done != null && firstAudio != null ? t.done - heardFrom + ttsStartDelay : null;
  const ends = [rel(t.done), rel(audioStop), rel(t.request)].filter((x) => x != null);
  return {
    segs,
    total: Math.max(1, ...ends, ...Object.values(segs).flat().map((s) => s.to)),
    marker: t.firstAudio != null ? rel(t.firstAudio) : null,
    stats: {
      asr: t.speechStart != null && t.asrFinal != null ? t.asrFinal - t.speechStart : null,
      endpoint: t.endpoint != null && t.asrFinal != null ? t.endpoint - t.asrFinal : null,
      firstToken: spans.find((s) => s.kind === "llm" && s.first_token_ms != null)?.first_token_ms ?? null,
      firstSentence: t.firstSentence != null ? t.firstSentence - t.request : null,
      llmTotal: t.done != null ? t.done - t.request : null,
      network: t.server && t.done != null ? Math.max(0, t.done - t.request - t.server.total_ms) : null,
      tools: spans.filter((s) => s.kind === "tool").map((s) => `${s.name} ${fmt(s.end_ms - s.start_ms)}`),
      tts: audioStop != null && t.firstAudio != null ? audioStop - t.firstAudio : null,
      firstAudio,
      batch,
      interrupted: Boolean(t.interruptedAt),
      typed: Boolean(t.typed),
    },
  };
}

/** Renders the pipeline telemetry panel: one timing bar per turn (ASR, endpoint, LLM, tools, TTS) on a shared axis. */
export class PipelineView {
  constructor({ list, summary, empty, axis }) {
    this.list = list;
    this.summary = summary;
    this.empty = empty;
    this.axis = axis;
    this.rows = [];
    this.live = false;
  }

  clear() {
    this.rows = [];
    this.list.innerHTML = "";
    this.summary.textContent = "";
    this.summary.classList.add("hidden");
    this.axis.innerHTML = "";
    this.axis.classList.add("hidden");
    this.empty.hidden = false;
  }

  /** Adds a measured turn; returns its analysis (first audio etc.) for the live telemetry chip. */
  add(timing) {
    const a = analyzeTurn(timing);
    this.rows.push({ timing, a });
    this.empty.hidden = true;
    this._render();
    this._summary();
    return a;
  }

  /** Marks the newest row as the active turn while a call is in progress. */
  setLive(live) {
    if (this.live === live) return;
    this.live = live;
    if (this.rows.length) this._render();
  }

  _scale() {
    const secs = Math.max(3, Math.ceil(Math.max(...this.rows.map((r) => r.a.total)) / 1000));
    const step = secs <= 14 ? 1 : secs <= 28 ? 2 : 5;
    return { max: Math.ceil(secs / step) * step * 1000, step: step * 1000 };
  }

  _render() {
    const scale = this._scale();
    const ticks = [];
    for (let t = 0; t <= scale.max; t += scale.step) ticks.push(t);
    const pct = (ms) => `${((ms / scale.max) * 100).toFixed(2)}%`;
    this.gridlines = ticks.slice(1, -1).map((t) => `<span class="pipe-gridline" style="left:${pct(t)}"></span>`).join("");
    this.axis.innerHTML = `<span></span><div class="pipe-ticks">${ticks.map((t) => `<span style="left:${pct(t)}">${t / 1000}s</span>`).join("")}</div><span></span>`;
    this.axis.classList.remove("hidden");
    const n = this.rows.length;
    this.list.innerHTML = this.rows
      .map((r, i) => `<li class="pipe-row">${this._row(i + 1, r.timing, r.a, scale, this.live && i === n - 1)}</li>`)
      .reverse()
      .join("");
  }

  _summary() {
    const xs = this.rows.filter((r) => r.a.stats.firstAudio != null && r.a.stats.batch != null);
    if (!xs.length) return;
    const avg = (k) => xs.reduce((s, r) => s + r.a.stats[k], 0) / xs.length;
    const s = avg("firstAudio");
    const b = avg("batch");
    this.summary.classList.remove("hidden");
    this.summary.innerHTML = `Average first audio <strong class="text-emerald-700">${fmt(s)}</strong> streaming vs <strong class="text-rose-700">${fmt(b)}</strong> batch (−${fmt(Math.max(0, b - s))}) • ${xs.length} turn${xs.length > 1 ? "s" : ""}`;
  }

  _row(n, t, a, scale, active) {
    const pct = (x) => `${Math.max(0, Math.min(100, (x / scale.max) * 100)).toFixed(2)}%`;
    const bar = (s, low = false) => {
      const w = Math.max(0.4, ((s.to - s.from) / scale.max) * 100);
      const tick = s.tick != null ? `<span class="seg-tick" style="left:${(((s.tick - s.from) / Math.max(1, s.to - s.from)) * 100).toFixed(1)}%"></span>` : "";
      const text = w > 6 ? fmt(s.to - s.from) : "";
      return `<span class="seg ${s.cls}${low ? " seg-low" : ""}" style="left:${pct(s.from)};width:${w.toFixed(2)}%" title="${esc(`${s.label}: ${s.tip}`)}">${tick}<span class="seg-label">${text}</span></span>`;
    };
    const st = a.stats;
    const who = t.userText ? `You: “${esc(t.userText.length > 60 ? t.userText.slice(0, 57) + "…" : t.userText)}”${st.typed ? " (typed)" : ""}` : "Call connected (greeting)";
    const chip = (cls, label, v) => (v == null ? "" : `<span class="pipe-chip ${cls}">${label} <b>${v}</b></span>`);
    const saved = st.batch != null && st.firstAudio != null ? st.batch - st.firstAudio : null;
    return `
      <div class="pipe-grid">
        <p class="text-sm"><span class="font-semibold">Turn ${n}</span>${active ? ' <span class="text-xs font-semibold text-emerald-700">(active)</span>' : ""}</p>
        <div class="pipe-track" aria-hidden="true">
          ${this.gridlines}
          ${a.segs.asr.map((s) => bar(s)).join("")}${a.segs.llm.map((s) => bar(s)).join("")}${a.segs.tts.map((s) => bar(s, true)).join("")}
          ${a.marker != null ? `<span class="pipe-marker" style="left:${pct(a.marker)}"></span>` : ""}
        </div>
        <p class="pipe-stats">
          ${st.firstAudio != null ? `first audio <b class="text-emerald-700">${fmt(st.firstAudio)}</b>` : "no audio"}
          ${st.batch != null ? ` · batch ≈ <b class="text-rose-700">${fmt(st.batch)}</b>` : ""}
          <br><span class="text-slate-500">Turn duration: ${fmt(a.total)}${saved != null && saved > 50 ? ` · saved ${fmt(saved)}` : ""}</span>
        </p>
      </div>
      <p class="pipe-detail">
        <span>${who}</span>${st.interrupted ? ' <span class="pipe-chip seg-guard-chip">barge-in</span>' : ""}
        ${t.server?.trace_id ? `<code class="text-[11px] text-slate-500" title="Trace ID (matches the server log line)">${esc(t.server.trace_id)}</code>` : ""}
        ${t.stt || t.tts ? `<span class="text-slate-500">${[t.stt && `ASR (${esc(t.stt)})`, t.tts && `TTS (${esc(t.tts)})`].filter(Boolean).join(" · ")}</span>` : ""}
      </p>
      <details class="pipe-detail">
        <summary class="cursor-pointer select-none text-slate-600">Stage timings</summary>
        <p class="mt-1 flex flex-wrap gap-1.5">
        ${chip("chip-asr", "ASR (streaming)", st.asr != null ? fmt(st.asr) : null)}
        ${chip("chip-endpoint", "endpoint", st.endpoint != null ? fmt(st.endpoint) : null)}
        ${chip("chip-llm", "LLM first token", st.firstToken != null ? fmt(st.firstToken) : null)}
        ${chip("chip-llm", "first sentence", st.firstSentence != null ? fmt(st.firstSentence) : null)}
        ${chip("chip-llm", "full reply", st.llmTotal != null ? fmt(st.llmTotal) : null)}
        ${st.tools.map((x) => chip("chip-tool", "tool", esc(x))).join("")}
        ${chip("chip-tts", "TTS speaking", st.tts != null ? fmt(st.tts) : null)}
        ${chip("chip-net", "network", st.network != null ? fmt(st.network) : null)}
        </p>
      </details>`;
  }
}
