// Turn pipeline view: one Gantt row per turn built from real measured timings.
//   Mic/ASR lane:  ASR (streaming partials while the user speaks) → endpoint (silence wait)
//   LLM lane:      server LLM rounds (first-token tick) and tool calls
//   TTS lane:      first audio → last audio (red marker = first audio heard)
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

/** Renders the 'Turn pipeline' panel: one timing bar per turn (ASR, endpoint, LLM, tools, TTS). */
export class PipelineView {
  constructor({ list, summary, empty }) {
    this.list = list;
    this.summary = summary;
    this.empty = empty;
    this.rows = [];
  }

  clear() {
    this.rows = [];
    this.list.innerHTML = "";
    this.summary.textContent = "";
    this.empty.hidden = false;
  }

  add(timing) {
    const a = analyzeTurn(timing);
    this.rows.push(a);
    this.empty.hidden = true;
    const n = this.rows.length;
    const li = document.createElement("li");
    li.className = "pipe-row";
    li.innerHTML = this._row(n, timing, a);
    this.list.prepend(li);
    this._summary();
  }

  _summary() {
    const xs = this.rows.filter((r) => r.stats.firstAudio != null && r.stats.batch != null);
    if (!xs.length) return;
    const avg = (k) => xs.reduce((s, r) => s + r.stats[k], 0) / xs.length;
    const s = avg("firstAudio");
    const b = avg("batch");
    this.summary.innerHTML = `Average over ${xs.length} turn${xs.length > 1 ? "s" : ""}: first audio <strong class="text-emerald-700">${fmt(s)}</strong> streaming vs <strong class="text-rose-700">${fmt(b)}</strong> batch, saving ${fmt(Math.max(0, b - s))}.`;
  }

  _row(n, t, a) {
    const pct = (x) => `${Math.max(0, Math.min(100, (x / a.total) * 100)).toFixed(2)}%`;
    const bar = (s) => {
      const w = Math.max(0.6, ((s.to - s.from) / a.total) * 100);
      const tick = s.tick != null ? `<span class="seg-tick" style="left:${(((s.tick - s.from) / Math.max(1, s.to - s.from)) * 100).toFixed(1)}%"></span>` : "";
      return `<span class="seg ${s.cls}" style="left:${pct(s.from)};width:${w.toFixed(2)}%" title="${esc(s.tip)}">${tick}<span class="seg-label">${esc(s.label)}</span></span>`;
    };
    const lane = (name, segs) => `
      <div class="pipe-lane"><span class="pipe-lane-name">${name}</span>
        <div class="pipe-track">${segs.map(bar).join("")}${a.marker != null ? `<span class="pipe-marker" style="left:${pct(a.marker)}"></span>` : ""}</div>
      </div>`;
    const st = a.stats;
    const who = t.userText ? `You: “${esc(t.userText.length > 60 ? t.userText.slice(0, 57) + "…" : t.userText)}”${st.typed ? " (typed)" : ""}` : "Call connected (greeting)";
    const chip = (cls, label, v) => (v == null ? "" : `<span class="pipe-chip ${cls}">${label} <b>${v}</b></span>`);
    const saved = st.batch != null && st.firstAudio != null ? st.batch - st.firstAudio : null;
    return `
      <div class="flex flex-wrap items-baseline justify-between gap-2">
        <p class="text-sm"><span class="font-semibold">Turn ${n}</span>${t.server?.trace_id ? ` <code class="text-[11px] text-slate-500" title="Trace ID (matches the server log line)">${esc(t.server.trace_id)}</code>` : ""} <span class="text-slate-600">· ${who}</span>${st.interrupted ? ' <span class="pipe-chip seg-guard-chip">barge-in</span>' : ""}</p>
        <p class="text-sm tabular-nums">
          ${st.firstAudio != null ? `first audio <b class="text-emerald-700">${fmt(st.firstAudio)}</b>` : "no audio"}
          ${st.batch != null ? `<span class="text-slate-500">· batch ≈ </span><b class="text-rose-700">${fmt(st.batch)}</b>` : ""}
          ${saved != null && saved > 50 ? `<span class="text-slate-500">(−${fmt(saved)})</span>` : ""}
        </p>
      </div>
      <div aria-hidden="true" class="mt-2 space-y-1">
        ${lane(`Mic · ASR${t.stt ? ` · ${esc(t.stt)}` : ""}`, a.segs.asr)}
        ${lane("LLM · tools", a.segs.llm)}
        ${lane(`TTS${t.tts ? ` · ${esc(t.tts)}` : ""}`, a.segs.tts)}
        <div class="pipe-axis"><span>0</span><span>${fmt(a.total / 2)}</span><span>${fmt(a.total)}</span></div>
      </div>
      <p class="mt-2 flex flex-wrap gap-1.5 text-xs">
        ${chip("chip-asr", "ASR (streaming)", st.asr != null ? fmt(st.asr) : null)}
        ${chip("chip-endpoint", "endpoint", st.endpoint != null ? fmt(st.endpoint) : null)}
        ${chip("chip-llm", "LLM first token", st.firstToken != null ? fmt(st.firstToken) : null)}
        ${chip("chip-llm", "first sentence", st.firstSentence != null ? fmt(st.firstSentence) : null)}
        ${chip("chip-llm", "full reply", st.llmTotal != null ? fmt(st.llmTotal) : null)}
        ${st.tools.map((x) => chip("chip-tool", "tool", esc(x))).join("")}
        ${chip("chip-tts", "TTS speaking", st.tts != null ? fmt(st.tts) : null)}
        ${chip("chip-net", "network", st.network != null ? fmt(st.network) : null)}
      </p>`;
  }
}
