// Page controller: wires the 3-panel UI (agent list + active agent card, voice hub with orb / Start-Pause /
// End / Mute / timer / telemetry, transcript with tool chips), the API Configuration dialog (vendor connectors
// + which vendor is the brain / ears / voice) and the pipeline telemetry panel, and starts a VoiceSession per call.
import { getJSON } from "./api.js";
import {
  clearLlmSettings, isRemembered, llmHeaders, loadLlmSettings, loadVoice, openAiVoiceAvailable,
  loadSpeechSettings, effectiveStt, loadConnectorKeys, saveConnectors, openAiTtsHeaders, SPEECH_CONNECTORS, ELEVEN_VOICES, DEFAULT_ELEVEN_VOICE, DEEPGRAM_VOICES, DEFAULT_DEEPGRAM_VOICE,
} from "./settings.js";
import { createSpeechProviders } from "./speech.js";
import { Orb } from "./orb.js";
import { VoiceSession } from "./voice.js";
import { loadSilero } from "./silero.js";
import { PipelineView } from "./pipeline.js";
import { initPhone } from "./phone.js";

const $ = (id) => document.getElementById(id);
const els = {
  list: $("agent-list"), title: $("agent-title"), callBtn: $("call-btn"), endBtn: $("end-btn"),
  timer: $("timer"), status: $("status"), banner: $("banner"), lang: $("lang-chip"),
  persona: $("persona-name"), heading: $("transcript-heading"), log: $("transcript"),
  empty: $("transcript-empty"), partial: $("partial"), scroll: $("transcript-scroll"),
  form: $("text-form"), input: $("text-input"), send: $("send-btn"), showTools: $("show-tools"),
  dialog: $("code-dialog"), codeInput: $("code-input"),
  settingsBtn: $("settings-btn"), settingsLabel: $("settings-label"), settingsDialog: $("settings-dialog"),
  setModel: $("set-model"), setRemember: $("set-remember"), setVoice: $("set-voice"), setModelRow: $("set-model-row"),
  setVoiceRow: $("set-voice-row"), setLiveNote: $("set-live-note"),
  stages: { stt: $("stage-stt"), llm: $("stage-llm"), tts: $("stage-tts") },
  activeAgent: $("active-agent"), callMeta: $("call-meta"), telemetry: $("telemetry"),
  muteBtn: $("mute-btn"), callSettingsBtn: $("call-settings-btn"),
  keyStatus: $("key-status"), avatar: $("persona-avatar"),
};

const ICONS = {
  cart: '<path d="M3 4h2l2.4 10.2a1 1 0 0 0 1 .8h8.9a1 1 0 0 0 1-.8L20 7H6.2"/><circle cx="9" cy="19" r="1.4"/><circle cx="17" cy="19" r="1.4"/>',
  bag: '<path d="M6 8h12l-1 12H7L6 8z"/><path d="M9 8V6a3 3 0 0 1 6 0v2"/>',
  agent: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
};
const svg = (paths, cls = "h-4 w-4") =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" class="${cls}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`;
const BTN_ICONS = {
  start: '<path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1 1 .4 1.9.7 2.8a2 2 0 0 1-.5 2.1L8 9.9a16 16 0 0 0 6 6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.8.7a2 2 0 0 1 1.7 2z"/>',
  again: '<path d="M3 12a9 9 0 0 1 15.5-6.2L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-15.5 6.2L3 16"/><path d="M3 21v-5h5"/>',
  wrench: '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z"/>',
  pause: '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>',
  resume: '<path d="m7 4 13 8-13 8z"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  eyeOff: '<path d="M9.9 4.2A10 10 0 0 1 12 4c6.4 0 10 8 10 8a17 17 0 0 1-2.2 3.2M6.6 6.6A17 17 0 0 0 2 12s3.6 8 10 8a9.7 9.7 0 0 0 5.4-1.6"/><path d="M14.1 14.1a3 3 0 0 1-4.2-4.2M2 2l20 20"/>',
};

let config = { access_code_required: false, server_llm_available: true, providers: [] };
let agents = [];
let agent = null;
let session = null;
let orb = null;
let pipeline = null;
let timer = { started: 0, elapsed: 0, handle: null };
let agentBubbles = new Map();

// ---------- rendering -------------------------------------------------------

function renderAgents() {
  els.list.innerHTML = "";
  for (const a of agents) {
    const selected = a.id === agent?.id;
    const live = selected && session?.active;
    const li = document.createElement("li");
    li.innerHTML = `
      <button type="button" class="agent-item ${selected ? "is-selected" : ""}" ${selected ? 'aria-current="true"' : ""} data-id="${a.id}">
        <svg aria-hidden="true" viewBox="0 0 24 24" class="h-5 w-5 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[a.icon] || ICONS.agent}</svg>
        <span class="flex-1 text-left">${escapeHtml(a.name)}</span>
        ${live ? '<span class="live-badge"><span aria-hidden="true">●</span> Live</span>' : ""}
      </button>`;
    li.querySelector("button").addEventListener("click", () => selectAgent(a.id));
    els.list.append(li);
  }
  document.getElementById("agent-picker").classList.toggle("hidden", agents.length < 2);
  renderActiveAgent();
}

function callState() {
  if (session?.active) return session.paused ? "Paused" : "Active";
  return session?.ended ? "Ended" : "Ready";
}

function renderActiveAgent() {
  if (!agent) return;
  const state = callState();
  const badge = { Active: "border-emerald-300 bg-emerald-50 text-emerald-800", Paused: "border-amber-300 bg-amber-50 text-amber-900", Ended: "border-slate-300 bg-slate-50 text-slate-700", Ready: "border-sky-300 bg-sky-50 text-sky-900" }[state];
  els.activeAgent.innerHTML = `
    <span class="agent-tile">${svg(ICONS[agent.icon] || ICONS.agent, "h-6 w-6")}</span>
    <div class="min-w-0 flex-1">
      <p class="font-semibold">${escapeHtml(agent.name)}</p>
      <p id="active-agent-call" class="text-xs text-slate-600"></p>
      <p class="truncate text-xs text-slate-500" title="${escapeHtml(agent.description || "")}">${escapeHtml(agent.category || agent.description || "")}</p>
    </div>
    <span class="chip shrink-0 font-semibold ${badge}"><span class="dot ${state === "Active" ? "bg-emerald-500" : "bg-current"}" aria-hidden="true"></span>${state}</span>`;
  renderCallMeta();
}

/** Call status lines (hub header + active agent card), refreshed on every status change and timer tick. */
function renderCallMeta() {
  if (!agent) return;
  const t = els.timer.textContent;
  const mode = session?.paused ? "Paused" : { listening: "Listening", thinking: "Thinking", speaking: "Speaking" }[session?.status] || "";
  let meta = "Ready to call";
  let card = `Persona: ${agent.persona.name}`;
  if (session?.active) {
    meta = `Call connected • ${t}${mode ? ` • ${mode}` : ""}${session.muted ? " • Muted" : ""}`;
    card = `Call in progress • ${t}`;
  } else if (session?.ended) {
    meta = card = `Call ended • ${t}`;
  }
  els.callMeta.textContent = meta;
  const line = document.getElementById("active-agent-call");
  if (line) line.textContent = card;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function bubble(role, text, { lang, illustrative = false } = {}) {
  const li = document.createElement("li");
  li.className = `bubble-row ${role === "user" ? "justify-end" : "justify-start"}`;
  const b = document.createElement("p");
  b.className = `bubble ${role === "user" ? "bubble-user" : "bubble-agent"}`;
  if (lang && lang !== "en") b.lang = lang;
  b.textContent = text;
  const sr = document.createElement("span");
  sr.className = "sr-only";
  sr.textContent = role === "user" ? "You: " : `${agent.persona.name}: `;
  b.prepend(sr);
  li.append(b);
  if (illustrative) li.setAttribute("aria-hidden", "true");
  els.log.append(li);
  scrollDown();
  return b;
}

function systemLine(text, kind = "tool") {
  const li = document.createElement("li");
  li.className = `system-line ${kind === "tool" ? "tool-line" : ""}`;
  li.textContent = text;
  els.log.append(li);
  scrollDown();
}

/** A tool call in the transcript: chip + short result; raw args/result shown only with "Show tool logs". */
function toolLine(name, summary, raw) {
  const li = document.createElement("li");
  li.className = "tool-entry";
  const row = document.createElement("div");
  row.className = "tool-line";
  const chip = document.createElement("span");
  chip.className = "tool-chip";
  chip.innerHTML = `${svg(BTN_ICONS.wrench, "h-3 w-3")}<span></span>`;
  chip.lastChild.textContent = `tool: ${name}`;
  const arrow = document.createElement("span");
  arrow.setAttribute("aria-hidden", "true");
  arrow.textContent = "→";
  const result = document.createElement("span");
  result.className = "tool-result";
  result.textContent = summary;
  result.title = summary;
  row.append(chip, arrow, result);
  li.append(row);
  if (raw) {
    const pre = document.createElement("pre");
    pre.className = "tool-log";
    pre.textContent = raw;
    li.append(pre);
  }
  els.log.append(li);
  scrollDown();
}

function scrollDown() {
  els.empty.classList.toggle("hidden", els.log.children.length > 0 || !els.partial.classList.contains("hidden"));
  els.scroll.scrollTop = els.scroll.scrollHeight;
}

function showIllustrative() {
  els.log.innerHTML = "";
  els.heading.textContent = "Illustrative transcript";
  for (const line of agent.sample_transcript) bubble(line.role === "user" ? "user" : "agent", line.text, { illustrative: true });
}

function setBanner(text) {
  els.banner.textContent = text || "";
  els.banner.classList.toggle("hidden", !text);
}

function idleText() {
  return `Press Start Speaking to call ${agent.persona.name}.`;
}

const STATUS_TEXT = {
  listening: () => "Listening…",
  thinking: () => `${agent.persona.name} is thinking…`,
  speaking: () => `${agent.persona.name} is speaking…`,
  paused: () => "Paused",
};

function renderControls() {
  const active = session?.active;
  const paused = session?.paused;
  const [icon, label] = !active ? (session?.ended ? ["again", "Start again"] : ["start", "Start Speaking"]) : paused ? ["resume", "Resume"] : ["pause", "Pause"];
  els.callBtn.innerHTML = `${svg(BTN_ICONS[icon])}${label}`;
  els.callBtn.setAttribute("aria-label", !active ? `Start a call with ${agent.persona.name}` : paused ? "Resume call" : "Pause call");
  els.callBtn.setAttribute("aria-pressed", active && !paused ? "true" : "false");
  els.endBtn.classList.toggle("hidden", !active);
  els.timer.classList.toggle("hidden", !active && !session?.ended);
  els.timer.parentElement.classList.toggle("hidden", els.timer.classList.contains("hidden"));
  els.timer.parentElement.classList.toggle("flex", !els.timer.classList.contains("hidden"));
  els.input.disabled = els.send.disabled = !active;
  els.lang.classList.toggle("hidden", !active);
  els.muteBtn.disabled = !active || !session?.withMic;
  els.muteBtn.setAttribute("aria-pressed", active && session?.muted ? "true" : "false");
  pipeline?.setLive(Boolean(active));
  renderAgents();
}

// ---------- timer -------------------------------------------------------------

function fmt(ms) {
  const s = Math.floor(ms / 1000);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
function timerStart() {
  timer = { started: Date.now(), elapsed: 0, handle: setInterval(timerTick, 250) };
  timerTick();
}
function timerPause() {
  timer.elapsed += Date.now() - timer.started;
  timer.started = 0;
}
function timerResume() {
  timer.started = Date.now();
}
function timerStop() {
  if (timer.started) timerPause();
  clearInterval(timer.handle);
  timerTick();
}
function timerTick() {
  els.timer.textContent = fmt(timer.elapsed + (timer.started ? Date.now() - timer.started : 0));
  renderCallMeta();
}

// ---------- session wiring ----------------------------------------------------

const ui = {
  onStatus(status) {
    const text = STATUS_TEXT[status];
    if (text && session && !session.ended) els.status.textContent = text();
    renderControls();
  },
  onAgentTurnStart(seq) {
    agentBubbles.set(seq, null);
  },
  onAgentSentence(seq, text, lang) {
    let b = agentBubbles.get(seq);
    if (!b) {
      b = bubble("agent", text, { lang });
      agentBubbles.set(seq, b);
    } else {
      b.append(document.createTextNode(" " + text));
      scrollDown();
    }
  },
  onUserPartial(text) {
    els.partial.innerHTML = "";
    els.partial.classList.remove("hidden");
    const p = document.createElement("p");
    p.className = "bubble bubble-user bubble-partial ml-auto";
    p.textContent = text;
    els.partial.append(p);
    scrollDown();
  },
  onUserFinal(text) {
    els.partial.classList.add("hidden");
    els.partial.innerHTML = "";
    this._lastUser = bubble("user", text);
  },
  onUserRedacted(text) {
    if (this._lastUser) {
      this._lastUser.lastChild.textContent = text;
    }
    systemLine("Payment details were removed from the transcript. Never share card details on a call.", "guard");
  },
  onTool(ev) {
    const summary = {
      get_cart: () => `${ev.result.items?.map((i) => i.short_name).join(", ") || "Empty cart"}${ev.result.total ? ` • $${ev.result.total.toFixed(2)}` : ""} • Checked cart`,
      get_offer: () => (ev.result.found ? `Applied: $${ev.result.instant_savings} off${ev.result.free_shipping ? " + free shipping" : ""}` : "No offer"),
      search_products: () => `"${ev.args.query}" → ${ev.result.results?.map((r) => r.name).join(", ") || "no matches"}`,
      add_item_to_cart: () => (ev.result.ok ? `added ${ev.result.added.quantity} × ${ev.result.added.name} · cart $${ev.result.cart.total.toFixed(2)}` : ev.result.message),
      modify_cart: () => (ev.result.ok ? (ev.result.removed ? `removed ${ev.result.removed.name}` : `updated to ${ev.result.updated.quantity} × ${ev.result.updated.name}`) + ` · cart $${ev.result.cart.total.toFixed(2)}` : ev.result.message),
      get_recommendations: () => `suggest: ${ev.result.results?.map((r) => r.name).join(", ") || "none"}`,
      place_order: () => (ev.result.ok ? `order ${ev.result.order_id} placed (demo) · $${ev.result.total.toFixed(2)} · ${ev.result.fulfillment}, ${ev.result.delivery_estimate}` : `order failed: ${ev.result.message}`),
      end_call: () => `ending call (${ev.args.reason || "completed"})`,
      handoff_to_human: () => "handing off to a human agent",
    }[ev.name];
    toolLine(ev.name, summary ? summary() : "done", `args: ${JSON.stringify(ev.args ?? {})}\nresult: ${JSON.stringify(ev.result ?? {}, null, 1)}`);
  },
  onState(state) {
    const l = agent.languages.find((x) => x.code === state.language);
    els.lang.textContent = l ? l.name : state.language;
    if (state.handoff) setBanner("A human colleague will call you back shortly.");
  },
  onTurnMetrics(timing) {
    const a = pipeline.add(timing);
    const n = pipeline.rows.length;
    const first = a.stats.firstAudio;
    els.telemetry.innerHTML = `<span aria-hidden="true">⚡</span> Real-time telemetry • First audio: <b class="font-mono">${first != null ? `${Math.round(first)} ms` : "–"}</b> • Turn #${n}`;
    els.telemetry.classList.remove("hidden");
  },
  callTime() {
    return els.timer.textContent;
  },
  onBargeIn({ at } = {}) {
    systemLine(`✋ Interrupted by user${at ? ` at ${at}` : ""}`, "guard");
  },
  onError(message) {
    setBanner(message);
  },
  onAccessDenied() {
    sessionStorage.removeItem("demoCode");
    setBanner("Access code rejected. Press Start Speaking to try again.");
    session?.end("access_denied");
  },
  onEnded({ reason, state }) {
    timerStop();
    orb.detachMic();
    els.partial.classList.add("hidden");
    const why = { opt_out: "You won't be contacted again.", not_now: "We'll remind you later.", user: "", completed: "" }[reason] ?? "";
    els.status.textContent = `Call ended · ${els.timer.textContent}${why ? " · " + why : ""}`;
    if (state?.orders?.length) systemLine(`✓ Demo order ${state.orders[0].order_id} confirmed`, "guard");
    renderControls();
    els.callBtn.focus();
  },
};

/** force: phone calls always use the server's keys, so they need the code even when the visitor brought their own. */
async function ensureAccessCode({ force = false } = {}) {
  if (!config.access_code_required || sessionStorage.getItem("demoCode")) return true;
  if (!force && Object.keys(turnHeaders()).length) return true;
  els.codeInput.value = "";
  els.dialog.showModal();
  const result = await new Promise((r) => els.dialog.addEventListener("close", () => r(els.dialog.returnValue), { once: true }));
  if (result !== "ok" || !els.codeInput.value) return false;
  sessionStorage.setItem("demoCode", els.codeInput.value);
  return true;
}

// ---------- Settings: connectors (one key per vendor) + who does each job ----------------

/**
 * Headers for /turn. With nothing configured the browser asks for the scripted demo, unless the
 * server has its own LLM key; so a fresh visitor can always start a call.
 */
function turnHeaders() {
  const h = llmHeaders();
  if (Object.keys(h).length || config.server_llm_available) return h;
  return { "X-LLM-Provider": "demo" };
}

function effectiveVoice() {
  const v = loadVoice();
  if (v.startsWith("el:")) return loadSpeechSettings().elevenKey ? v : "browser";
  if (v.startsWith("dg:")) return loadSpeechSettings().deepgramKey ? v : "browser";
  return v !== "browser" && openAiVoiceAvailable(config.server_tts_available) ? v : "browser";
}

let elevenVoices = ELEVEN_VOICES;

/** The account's ElevenLabs voices (premade + cloned), if the key allows listing them; else the premade list. */
async function loadElevenVoices(key) {
  if (!key) return;
  try {
    const res = await fetch("https://api.elevenlabs.io/v1/voices", { headers: { "xi-api-key": key } });
    if (!res.ok) return;
    const { voices } = await res.json();
    if (voices?.length) {
      elevenVoices = voices.map((v) => ({ id: v.voice_id, name: v.name, desc: [v.labels?.descriptive, v.labels?.accent].filter(Boolean).join(", ") }));
    }
  } catch {
    /* offline or blocked: keep the premade list */
  }
}

function voiceLabel(v) {
  if (v === "browser") return "browser voice";
  if (v.startsWith("el:")) return `${elevenVoices.find((x) => `el:${x.id}` === v)?.name || "ElevenLabs"} voice`;
  if (v.startsWith("dg:")) return `${DEEPGRAM_VOICES.find((x) => `dg:${x.id}` === v)?.name || "Deepgram"} voice`;
  return `${v[0].toUpperCase() + v.slice(1)} voice`;
}

const shortName = (p) => p.label.replace(/ \(.*\)/, "");

const VENDOR_STYLE = {
  browser: { bg: "#e2e8f0", fg: "#334155", mark: "🌐" }, demo: { bg: "#e2e8f0", fg: "#334155", mark: "▶" }, server: { bg: "#e2e8f0", fg: "#334155", mark: "⚙" },
  openai: { bg: "#10a37f", mark: "AI" }, groq: { bg: "#f55036", mark: "g" }, gemini: { bg: "#4285f4", mark: "G" },
  sarvam: { bg: "#ff7a00", mark: "S" }, deepgram: { bg: "#111827", mark: "D" }, elevenlabs: { bg: "#111827", mark: "II" },
};

/**
 * Providers per pipeline stage. `vendor` names the connector whose key a card needs (one key can serve
 * several stages: Deepgram = STT + TTS, OpenAI = LLM + TTS). Free cards (no vendor) are the defaults.
 */
function stageOptions() {
  const sp = Object.fromEntries(SPEECH_CONNECTORS.map((c) => [c.id, c]));
  const llms = config.providers.filter((p) => p.needs_key);
  return {
    stt: [
      { id: "browser", label: "Browser", sub: "Web Speech API • free, Chrome/Edge" },
      { id: "deepgram", vendor: "deepgram", label: "Deepgram", sub: "Nova-3 • streaming recognition", key_url: sp.deepgram.key_url },
    ],
    llm: [
      ...(config.server_llm_available ? [{ id: "", style: "server", label: "Server default", sub: "This server's own LLM key" }] : []),
      { id: "demo", label: "Scripted demo", sub: "Offline • free, no key" },
      ...llms.map((p) => ({ id: p.id, vendor: p.id, label: shortName(p), sub: p.default_model, key_url: p.key_url })),
    ],
    tts: [
      { id: "browser", label: "Browser voice", sub: "speechSynthesis • free" },
      { id: "deepgram", vendor: "deepgram", label: "Deepgram", sub: "Aura-2 • streaming voices", key_url: sp.deepgram.key_url },
      { id: "elevenlabs", vendor: "elevenlabs", label: "ElevenLabs", sub: "Natural voice synthesis", key_url: sp.elevenlabs.key_url },
      { id: "openai", vendor: "openai", label: "OpenAI", sub: "gpt-4o-mini-tts via this server", optionalKey: Boolean(config.server_tts_available) },
    ],
  };
}

const ttsOf = (voice) => (voice === "browser" ? "browser" : voice.startsWith("dg:") ? "deepgram" : voice.startsWith("el:") ? "elevenlabs" : "openai");
const DEFAULT_TTS_VOICE = { browser: "browser", deepgram: DEFAULT_DEEPGRAM_VOICE, elevenlabs: DEFAULT_ELEVEN_VOICE, openai: "nova" };
const STAGE_NOUN = { stt: "", llm: " LLM", tts: "" };

// Dialog state, written to storage only on "Save & Use Active Connectors".
let draft = {}; // vendor id -> key
let sel = {}; // stage -> active option id
let voice = "browser"; // the chosen voice within the active TTS provider

const usable = (o) => !o.vendor || o.optionalKey || Boolean(draft[o.vendor]);
const freeDefault = (stage) => (stage === "llm" ? (config.server_llm_available ? "" : "demo") : "browser");

function renderStages() {
  const opts = stageOptions();
  for (const [stage, list] of Object.entries(opts)) {
    els.stages[stage].innerHTML = list
      .map((o) => {
        const st = VENDOR_STYLE[o.style || o.vendor || o.id] || VENDOR_STYLE.server;
        const keyId = `key-${stage}-${o.vendor}`;
        const keyRow = o.vendor
          ? `<div class="flex items-center gap-2 text-xs">
              <label for="${keyId}" class="w-14 shrink-0 font-medium text-slate-700">API Key:</label>
              <div class="key-line">
                <input id="${keyId}" data-vendor="${o.vendor}" type="password" autocomplete="off" spellcheck="false" class="key-input"
                  placeholder="${o.optionalKey ? "optional (server key)" : "paste key"}" aria-label="${escapeHtml(o.label)} API key${stage === "tts" && o.vendor !== "elevenlabs" ? " (voice)" : ""}" />
                <button type="button" class="eye-sm" aria-label="Show ${escapeHtml(o.label)} key" aria-pressed="false">${svg(BTN_ICONS.eye)}</button>
              </div>
              <span class="key-state" hidden></span>
            </div>
            <div class="flex items-center justify-between gap-2">
              <span class="standby" hidden>Standby • Ready to activate</span>
              ${o.key_url ? `<a href="${escapeHtml(o.key_url)}" target="_blank" rel="noopener noreferrer" class="ml-auto text-xs text-[#0067a0] underline">Get ${escapeHtml(o.label)} key</a>` : ""}
            </div>`
          : '<p class="flex items-center gap-1 text-xs text-slate-500"><span aria-hidden="true">✓</span>No key needed</p>';
        return `<div class="conn-card" data-stage="${stage}" data-id="${o.id}">
          <div class="flex items-center gap-3">
            <span class="conn-logo" style="background:${st.bg};color:${st.fg || "#fff"}" aria-hidden="true">${st.mark}</span>
            <div class="min-w-0 flex-1">
              <p class="flex flex-wrap items-center gap-2 text-sm font-semibold">${escapeHtml(o.label)}<span class="active-badge" hidden><span class="dot bg-emerald-500" aria-hidden="true"></span>Active${STAGE_NOUN[stage]}</span></p>
              <p class="truncate text-xs text-slate-600">${escapeHtml(o.sub)}</p>
            </div>
            <label class="use-btn"><input type="radio" name="stage-${stage}" value="${o.id}" class="sr-only" /><span class="radio-dot" aria-hidden="true"></span><span class="use-text"></span></label>
          </div>
          ${keyRow}
        </div>`;
      })
      .join("");
  }
  const dialog = els.settingsDialog;
  for (const input of dialog.querySelectorAll(".key-input[data-vendor]")) {
    input.value = draft[input.dataset.vendor] || "";
    input.addEventListener("input", () => onKeyInput(input));
    input.addEventListener("change", () => {
      if (input.dataset.vendor === "elevenlabs" && draft.elevenlabs) loadElevenVoices(draft.elevenlabs).then(renderVoiceSelect);
    });
  }
  for (const eye of dialog.querySelectorAll(".eye-sm")) {
    const input = eye.parentElement.querySelector("input");
    eye.addEventListener("click", () => {
      const on = input.type === "password";
      input.type = on ? "text" : "password";
      eye.setAttribute("aria-pressed", String(on));
      eye.innerHTML = svg(on ? BTN_ICONS.eyeOff : BTN_ICONS.eye);
    });
  }
  for (const radio of dialog.querySelectorAll('.use-btn input[type="radio"]')) {
    radio.addEventListener("change", () => {
      const stage = radio.name.slice("stage-".length);
      sel[stage] = radio.value;
      if (stage === "tts" && ttsOf(voice) !== radio.value) voice = DEFAULT_TTS_VOICE[radio.value];
      refreshStages();
    });
  }
  refreshStages();
}

/** Typing a key: mirror it into the other cards for the same vendor, and auto-activate a newly connected vendor where its stage is still on the free default. */
function onKeyInput(input) {
  const vendor = input.dataset.vendor;
  const was = Boolean(draft[vendor]);
  draft[vendor] = input.value.trim();
  for (const other of els.settingsDialog.querySelectorAll(`.key-input[data-vendor="${vendor}"]`)) if (other !== input) other.value = input.value;
  const now = Boolean(draft[vendor]);
  if (now && !was) {
    for (const [stage, list] of Object.entries(stageOptions())) {
      const o = list.find((x) => x.vendor === vendor);
      if (!o || sel[stage] !== freeDefault(stage)) continue;
      if (stage === "tts" && vendor === "openai") continue; // an OpenAI key is mostly for the brain; keep the voice choice
      sel[stage] = o.id;
      if (stage === "tts") voice = DEFAULT_TTS_VOICE[o.id];
    }
  }
  refreshStages();
}

/** Sync every card (active state, button text, key status) and the model / voice rows with the dialog state. */
function refreshStages() {
  const opts = stageOptions();
  for (const [stage, list] of Object.entries(opts)) {
    if (!list.some((o) => o.id === sel[stage] && usable(o))) {
      sel[stage] = freeDefault(stage);
      if (stage === "tts") voice = "browser";
    }
    for (const o of list) {
      const card = els.stages[stage].querySelector(`.conn-card[data-id="${o.id}"]`);
      const active = sel[stage] === o.id;
      const radio = card.querySelector('input[type="radio"]');
      radio.checked = active;
      radio.disabled = !usable(o);
      card.classList.toggle("is-active", active);
      card.querySelector(".active-badge").hidden = !active;
      card.querySelector(".use-text").textContent = active ? "Active / In Use" : usable(o) ? `Use ${o.label}` : "Add a key to use";
      const standby = card.querySelector(".standby");
      if (standby) standby.hidden = active || !draft[o.vendor];
      const state = card.querySelector(".key-state");
      if (state) {
        state.hidden = !draft[o.vendor];
        state.textContent = active ? "✓ Connected" : "✓ Saved";
      }
    }
  }
  const p = config.providers.find((x) => x.id === sel.llm && x.needs_key);
  els.setModelRow.hidden = !p;
  if (p) els.stages.llm.querySelector(`.conn-card[data-id="${p.id}"]`).append(els.setModelRow);
  els.setModel.placeholder = p?.default_model || "";
  renderVoiceSelect();
}

function renderVoiceSelect() {
  const tts = sel.tts;
  els.setVoiceRow.hidden = tts === "browser";
  els.stages.tts.querySelector(`.conn-card[data-id="${tts}"]`)?.append(els.setVoiceRow); // the voice picker sits inside the active provider's card
  const cap = (v) => v[0].toUpperCase() + v.slice(1);
  const lists = {
    browser: [opt("browser", "Browser voice")],
    deepgram: DEEPGRAM_VOICES.map((v) => opt(`dg:${v.id}`, `${v.name} · ${v.desc}`)),
    elevenlabs: elevenVoices.map((v) => opt(`el:${v.id}`, v.desc ? `${v.name} · ${v.desc}` : v.name)),
    openai: (config.tts_voices || []).map((v) => opt(v, cap(v))),
  };
  fillSelect(els.setVoice, lists[tts].join(""), voice, DEFAULT_TTS_VOICE[tts]);
  voice = els.setVoice.value;
}

const opt = (value, text) => `<option value="${escapeHtml(value)}">${escapeHtml(text)}</option>`;

/** Fill a <select>, keeping `want` if it's still offered, else `fallback`. */
function fillSelect(sel_, html, want, fallback) {
  sel_.innerHTML = html;
  sel_.value = want;
  if (sel_.value !== want) sel_.value = fallback;
}

function renderSettingsLabel() {
  const s = loadLlmSettings();
  const p = config.providers.find((x) => x.id === s?.provider);
  if (p && Object.keys(llmHeaders(s)).length) {
    els.settingsLabel.textContent = p.needs_key ? `${shortName(p)} · ${s.model || p.default_model}` : "Scripted demo";
  } else {
    els.settingsLabel.textContent = config.server_llm_available ? "Server LLM" : "Scripted demo";
  }
  els.settingsLabel.textContent += ` · ${voiceLabel(effectiveVoice())}`;
  if (effectiveStt() === "deepgram") els.settingsLabel.textContent += " · Deepgram";
  els.settingsBtn.title = els.settingsLabel.textContent;
  renderKeyStatus(s, p);
}

/** Header chip: always ready (the free demo needs nothing); shows how many vendors are connected. */
function renderKeyStatus(s, p) {
  const n = Object.entries(loadConnectorKeys()).filter(([k, v]) => v && !TEL_EXTRA.includes(k)).length;
  els.keyStatus.innerHTML = `<span class="dot bg-emerald-500" aria-hidden="true"></span><span class="text-emerald-700">Ready · ${n ? `${n} connected` : "demo mode"}</span>`;
  const v = effectiveVoice();
  const llmName = p && Object.keys(llmHeaders(s)).length ? (p.needs_key ? shortName(p) : "scripted demo") : config.server_llm_available ? "server" : "scripted demo";
  document.getElementById("legend-asr").textContent = `(${effectiveStt() === "deepgram" ? "Deepgram" : "browser"})`;
  document.getElementById("legend-llm").textContent = `(${llmName})`;
  document.getElementById("legend-tts").textContent = `(${v.startsWith("el:") ? "ElevenLabs" : v.startsWith("dg:") ? "Deepgram" : v === "browser" ? "browser" : "OpenAI"})`;
}

function showStage(stage, focus = false) {
  for (const tab of els.settingsDialog.querySelectorAll(".stage-tab")) {
    const on = tab.dataset.stage === stage;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !on;
    if (on && focus) tab.focus();
  }
}

function setupStageTabs() {
  const tabs = [...els.settingsDialog.querySelectorAll(".stage-tab")];
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => showStage(tab.dataset.stage));
    tab.addEventListener("keydown", (e) => {
      const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      showStage(tabs[(i + step + tabs.length) % tabs.length].dataset.stage, true);
    });
  });
}

// ---------- Telephony connector (your own Twilio) ---------------------------------------------
// Stored with the other connector keys: twilio (auth token), twilio_sid, twilio_number.
const TEL_EXTRA = ["twilio_sid", "twilio_number"];
const SID_RE = /^AC[0-9a-f]{32}$/;
const E164_RE = /^\+[1-9]\d{7,14}$/;
const normNumber = (n) => (n || "").replace(/[\s().-]/g, "");

function telStatus(keys) {
  const filled = [keys.twilio_sid, keys.twilio, keys.twilio_number].filter(Boolean).length;
  if (!filled) return { ok: false, hint: "Not connected. Phone calls use this server's line, if it has one." };
  if (keys.twilio_sid && !SID_RE.test(keys.twilio_sid)) return { ok: false, hint: "Account SID starts with AC followed by 32 hex characters." };
  if (keys.twilio_number && !E164_RE.test(normNumber(keys.twilio_number))) return { ok: false, hint: "Use international format, e.g. +17372508034." };
  if (filled < 3) return { ok: false, hint: "Fill in all three fields to connect." };
  if (!keys.deepgram) return { ok: true, hint: "✓ Ready. Also add a Deepgram key (ASR / STT tab): phone calls use it for speech." };
  return { ok: true, hint: "✓ Ready. Use “Call my phone” on the left." };
}

function refreshTelephony() {
  const { ok, hint } = telStatus(draft);
  $("tel-badge").hidden = !ok;
  $("tel-card").classList.toggle("is-active", ok);
  $("tel-hint").textContent = hint;
}

function setupTelephony() {
  for (const input of els.settingsDialog.querySelectorAll("[data-tel]")) {
    input.addEventListener("input", () => {
      draft[input.dataset.tel] = input.value.trim();
      refreshTelephony();
    });
  }
  const eye = $("tel-eye");
  eye.innerHTML = svg(BTN_ICONS.eye);
  eye.addEventListener("click", () => {
    const input = $("tel-token");
    const on = input.type === "password";
    input.type = on ? "text" : "password";
    eye.setAttribute("aria-pressed", String(on));
    eye.innerHTML = svg(on ? BTN_ICONS.eyeOff : BTN_ICONS.eye);
  });
}

/** The user's Twilio connector for "Call my phone", or null if it isn't complete. */
function getTelephony() {
  const keys = loadConnectorKeys();
  if (!telStatus(keys).ok) return null;
  const v = effectiveVoice();
  return {
    sid: keys.twilio_sid, token: keys.twilio, from: normNumber(keys.twilio_number), deepgramKey: keys.deepgram || "",
    voice: v.startsWith("dg:") ? v.slice(3) : "", headers: turnHeaders(),
  };
}

let refreshPhone = () => {};

async function openSettings(stage = "llm") {
  const s = loadLlmSettings();
  draft = { ...loadConnectorKeys() };
  sel = { stt: effectiveStt(), llm: s?.provider ?? freeDefault("llm"), tts: ttsOf(effectiveVoice()) };
  voice = effectiveVoice();
  els.setModel.value = s?.model || "";
  els.setRemember.checked = isRemembered();
  renderStages();
  for (const input of els.settingsDialog.querySelectorAll("[data-tel]")) input.value = draft[input.dataset.tel] || "";
  refreshTelephony();
  showStage(stage);
  if (draft.elevenlabs) loadElevenVoices(draft.elevenlabs).then(renderVoiceSelect);
  els.setLiveNote.classList.toggle("hidden", !session?.active);
  els.settingsDialog.showModal();
  const result = await new Promise((r) => els.settingsDialog.addEventListener("close", () => r(els.settingsDialog.returnValue), { once: true }));
  if (result === "save") {
    saveConnectors({ keys: draft, llm: sel.llm, model: els.setModel.value.trim(), stt: sel.stt, voice }, els.setRemember.checked);
    setBanner("");
  } else if (result === "clear") {
    clearLlmSettings();
  }
  renderSettingsLabel();
  refreshPhone();
  return result === "save";
}

async function startCall() {
  setBanner("");
  if (!(await ensureAccessCode())) return;
  const speech = loadSpeechSettings();
  const { stt, tts } = createSpeechProviders(agent.languages.find((l) => l.code === agent.default_language).speech_locale, {
    voice: effectiveVoice(),
    getHeaders: () => ({ ...openAiTtsHeaders(), ...(sessionStorage.getItem("demoCode") ? { "X-Demo-Code": sessionStorage.getItem("demoCode") } : {}) }),
    onFallback: (why) => setBanner(`Natural voice unavailable (${why}). Using the browser voice.`),
    stt: effectiveStt(speech),
    deepgramKey: speech.deepgramKey,
    elevenKey: speech.elevenKey,
    getStream: () => orb.stream,
    onSttFallback: (why) => setBanner(`Deepgram unavailable (${why}). Using the browser's speech recognition.`),
  });
  session = new VoiceSession({ agent, stt, tts, orb, ui, getAccessCode: () => sessionStorage.getItem("demoCode"), getHeaders: () => turnHeaders() });
  if (new URLSearchParams(location.search).has("debug")) window.__session = session;
  agentBubbles = new Map();
  pipeline.clear();
  els.log.innerHTML = "";
  els.heading.textContent = "Live transcript";
  els.lang.textContent = agent.languages.find((l) => l.code === agent.default_language).name;

  els.telemetry.classList.add("hidden");
  let withMic = stt.supported;
  if (!window.isSecureContext) {
    withMic = false;
    setBanner("Microphone needs HTTPS. Type your replies below.");
  } else if (!stt.supported) {
    setBanner("Speech recognition isn't supported in this browser (try Chrome or Edge). Type your replies below.");
  } else {
    const err = await orb.attachMic();
    if (err) {
      withMic = false;
      setBanner("Microphone unavailable. Type your replies below.");
    }
  }
  timerStart();
  session.start({ withMic });
  renderControls();
  if (!withMic) els.input.focus();
}

function onCallButton() {
  if (!session?.active) return startCall();
  if (session.paused) {
    session.resume();
    timerResume();
  } else {
    session.pause();
    timerPause();
  }
  renderControls();
}

function selectAgent(id) {
  if (session?.active) {
    if (agent.id === id) return;
    session.end("switched");
  }
  agent = agents.find((a) => a.id === id);
  session = null;
  els.title.textContent = agent.name;
  els.persona.textContent = agent.persona.name;
  els.status.textContent = idleText();
  els.timer.classList.add("hidden");
  els.timer.parentElement.classList.add("hidden");
  setBanner("");
  showIllustrative();
  renderControls();
}

// ---------- boot ----------------------------------------------------------------

async function boot() {
  orb = new Orb($("orb"));
  pipeline = new PipelineView({ list: $("pipeline-list"), summary: $("pipeline-summary"), empty: $("pipeline-empty"), axis: $("pipeline-axis") });
  els.callBtn.addEventListener("click", onCallButton);
  els.endBtn.addEventListener("click", () => session?.end("user"));
  els.settingsBtn.addEventListener("click", () => openSettings());
  els.callSettingsBtn.addEventListener("click", () => openSettings());
  els.muteBtn.addEventListener("click", () => {
    if (!session?.active) return;
    session.setMuted(!session.muted);
    if (session.muted) els.partial.classList.add("hidden");
    renderControls();
  });
  const syncTools = () => els.log.classList.toggle("show-tool-logs", els.showTools.checked);
  els.showTools.addEventListener("change", syncTools);
  syncTools();
  els.setVoice.addEventListener("change", () => (voice = els.setVoice.value));
  setupStageTabs();
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.input.value.trim();
    if (!text || !session?.active) return;
    els.input.value = "";
    session.sendText(text);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && session?.active && !session.paused && !els.dialog.open && !els.settingsDialog.open) onCallButton();
  });
  try {
    [config, agents] = await Promise.all([getJSON("/api/config"), getJSON("/api/agents")]);
  } catch (err) {
    els.title.textContent = "Couldn't load agents";
    setBanner(err.message);
    return;
  }
  if (!agents.length) {
    els.title.textContent = "No agents configured";
    return;
  }
  els.callBtn.disabled = false;
  renderSettingsLabel();
  selectAgent(agents[0].id);
  setupTelephony();
  refreshPhone = initPhone({
    getAgentId: () => agent?.id,
    getAccessCode: async (needed) => {
      if (!needed) return "";
      return (await ensureAccessCode({ force: true })) ? sessionStorage.getItem("demoCode") || "" : null;
    },
    onAccessDenied: () => sessionStorage.removeItem("demoCode"),
    getTelephony,
    openTelephony: (stage = "telephony") => openSettings(stage),
  });
}

boot();
// Warm the speech-vs-noise model in the background so the first call's barge-in uses it from the start.
(window.requestIdleCallback || setTimeout)(() => loadSilero().catch(() => {}));
