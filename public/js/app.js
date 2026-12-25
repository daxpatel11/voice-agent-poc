// Page controller: wires the 3-panel UI (agent list + active agent card, voice hub with orb / Start-Pause /
// End / Mute / timer / telemetry, transcript with tool chips), the API Configuration dialog (LLM provider/key,
// STT/TTS choice) and the pipeline telemetry panel, and starts a VoiceSession per call.
import { getJSON } from "./api.js";
import {
  clearLlmSettings, isRemembered, llmHeaders, loadLlmSettings, loadVoice, openAiVoiceAvailable, saveLlmSettings, saveVoice,
  loadSpeechSettings, saveSpeechSettings, effectiveStt, ELEVEN_VOICES, DEFAULT_ELEVEN_VOICE, DEEPGRAM_VOICES, DEFAULT_DEEPGRAM_VOICE,
} from "./settings.js";
import { createSpeechProviders } from "./speech.js";
import { Orb } from "./orb.js";
import { VoiceSession } from "./voice.js";
import { PipelineView } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const els = {
  list: $("agent-list"), title: $("agent-title"), callBtn: $("call-btn"), endBtn: $("end-btn"),
  timer: $("timer"), status: $("status"), banner: $("banner"), lang: $("lang-chip"),
  persona: $("persona-name"), heading: $("transcript-heading"), log: $("transcript"),
  empty: $("transcript-empty"), partial: $("partial"), scroll: $("transcript-scroll"),
  form: $("text-form"), input: $("text-input"), send: $("send-btn"), showTools: $("show-tools"),
  dialog: $("code-dialog"), codeInput: $("code-input"),
  settingsBtn: $("settings-btn"), settingsLabel: $("settings-label"), settingsDialog: $("settings-dialog"),
  setProvider: $("set-provider"), setKey: $("set-key"), setModel: $("set-model"), setRemember: $("set-remember"),
  setVoice: $("set-voice"), setKeyRow: $("set-key-row"), setKeyLink: $("set-key-link"), setClear: $("set-clear"),
  setStt: $("set-stt"), setDgKey: $("set-dg-key"), setElKey: $("set-el-key"),
  setKeySection: $("set-key-section"), setLiveNote: $("set-live-note"),
  activeAgent: $("active-agent"), callMeta: $("call-meta"), telemetry: $("telemetry"),
  muteBtn: $("mute-btn"), callSettingsBtn: $("call-settings-btn"),
  connChip: $("conn-chip"), keyStatus: $("key-status"), avatar: $("persona-avatar"),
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
      <p class="mt-0.5 truncate text-xs text-slate-500" title="${escapeHtml(agent.description || "")}">${escapeHtml(agent.description || "")}</p>
    </div>
    <span class="chip shrink-0 font-semibold ${badge}"><span class="dot ${state === "Active" ? "bg-emerald-500" : "bg-current"}" aria-hidden="true"></span>${state}</span>`;
  renderCallMeta();
}

/** Call status lines (hub header + active agent card), refreshed on every status change and timer tick. */
function renderCallMeta() {
  if (!agent) return;
  const t = els.timer.textContent;
  const mode = session?.paused ? "Paused" : { listening: "Listening", thinking: "Thinking", speaking: "Speaking" }[session?.status] || "";
  let meta = "Ready to call • Headphones recommended • Best in Chrome/Edge";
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

function toolLine(name, summary) {
  const li = document.createElement("li");
  li.className = "tool-line";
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
  li.append(chip, arrow, result);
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
  speaking: () => `${agent.persona.name} is speaking… (just talk to interrupt)`,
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
    toolLine(ev.name, summary ? summary() : "done");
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

async function ensureAccessCode() {
  if (!config.access_code_required || sessionStorage.getItem("demoCode") || Object.keys(llmHeaders()).length) return true;
  els.codeInput.value = "";
  els.dialog.showModal();
  const result = await new Promise((r) => els.dialog.addEventListener("close", () => r(els.dialog.returnValue), { once: true }));
  if (result !== "ok" || !els.codeInput.value) return false;
  sessionStorage.setItem("demoCode", els.codeInput.value);
  return true;
}

// ---------- LLM settings (bring your own key) -------------------------------------

function hasUsableLlm() {
  return config.server_llm_available || Object.keys(llmHeaders()).length > 0;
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

function renderVoiceOptions(selected) {
  const cap = (v) => v[0].toUpperCase() + v.slice(1);
  const el = elevenVoices.map((v) => `<option value="el:${escapeHtml(v.id)}">${escapeHtml(v.name)}${v.desc ? ` · ${escapeHtml(v.desc)}` : ""}</option>`).join("");
  const dg = DEEPGRAM_VOICES.map((v) => `<option value="dg:${v.id}">${v.name} · ${v.desc}${v.id === DEEPGRAM_VOICES[0].id ? " (recommended)" : ""}</option>`).join("");
  const oa = (config.tts_voices || []).map((v) => `<option value="${v}">${cap(v)}${v === "nova" ? " (recommended)" : ""}</option>`).join("");
  els.setVoice.innerHTML =
    '<option value="browser">Browser voice (free)</option>' +
    `<optgroup label="Deepgram Aura-2 (streaming, uses the Deepgram key)">${dg}</optgroup>` +
    `<optgroup label="ElevenLabs (streaming, needs key)">${el}</optgroup>` +
    `<optgroup label="OpenAI (needs OpenAI key)">${oa}</optgroup>`;
  els.setVoice.value = selected;
  if (!els.setVoice.value) els.setVoice.value = selected.startsWith("el:") ? DEFAULT_ELEVEN_VOICE : "browser";
}

function renderSettingsLabel() {
  const s = loadLlmSettings();
  const p = config.providers.find((x) => x.id === s?.provider);
  if (p && Object.keys(llmHeaders(s)).length) {
    els.settingsLabel.textContent = p.needs_key ? `${p.label.replace(/ \(.*\)/, "")} · ${s.model || p.default_model}` : "Scripted demo";
  } else {
    els.settingsLabel.textContent = config.server_llm_available ? "AI settings" : "Add API key";
  }
  els.settingsLabel.textContent += ` · ${voiceLabel(effectiveVoice())}`;
  if (effectiveStt() === "deepgram") els.settingsLabel.textContent += " · Deepgram";
  els.settingsBtn.title = els.settingsLabel.textContent;
  renderKeyStatus(s, p);
}

/** Header chip: how many of the 3 keys (LLM, Deepgram, ElevenLabs) are added. Keys are not validated here. */
function renderKeyStatus(s, p) {
  const sp = loadSpeechSettings();
  const n = [Boolean(s?.apiKey), Boolean(sp.deepgramKey), Boolean(sp.elevenKey)].filter(Boolean).length;
  const ready = hasUsableLlm();
  els.keyStatus.innerHTML = `<span class="dot ${ready ? "bg-emerald-500" : "bg-amber-500"}" aria-hidden="true"></span><span class="${ready ? "text-emerald-700" : "text-amber-700"}">${ready ? "Ready" : "Setup needed"} (${n}/3)</span>`;
  const v = effectiveVoice();
  const llmName = p ? p.label.replace(/ \(.*\)/, "") : config.server_llm_available ? "server" : "";
  document.getElementById("legend-asr").textContent = `(${effectiveStt() === "deepgram" ? "Deepgram" : "browser"})`;
  document.getElementById("legend-llm").textContent = llmName ? `(${llmName})` : "";
  document.getElementById("legend-tts").textContent = `(${v.startsWith("el:") ? "ElevenLabs" : v.startsWith("dg:") ? "Deepgram" : v === "browser" ? "browser" : "OpenAI"})`;
}

function syncKeyBadges() {
  for (const badge of els.settingsDialog.querySelectorAll(".key-badge")) {
    const set = Boolean(document.getElementById(badge.dataset.for).value.trim());
    badge.classList.toggle("is-set", set);
    badge.textContent = set ? "✓ Key added" : "";
  }
}

function setupEyeButtons() {
  for (const btn of els.settingsDialog.querySelectorAll(".eye-btn")) {
    const input = document.getElementById(btn.dataset.for);
    const show = (on) => {
      input.type = on ? "text" : "password";
      btn.setAttribute("aria-pressed", String(on));
      btn.innerHTML = svg(on ? BTN_ICONS.eyeOff : BTN_ICONS.eye);
    };
    show(false);
    btn.addEventListener("click", () => show(input.type === "password"));
    input.addEventListener("input", syncKeyBadges);
    els.settingsDialog.addEventListener("close", () => show(false));
  }
}

function syncProviderFields() {
  const p = config.providers.find((x) => x.id === els.setProvider.value);
  const needsKey = p?.needs_key !== false;
  els.setKeyRow.hidden = !needsKey;
  els.setKeySection.textContent = `${p ? p.label.replace(/ \(.*\)/, "") : "Provider"} credentials`;
  els.setKey.required = needsKey;
  els.setModel.placeholder = p?.default_model || "";
  if (p?.key_url) {
    els.setKeyLink.href = p.key_url;
    els.setKeyLink.textContent = `Get a ${p.label.replace(/ \(.*\)/, "")} key`;
    els.setKeyLink.hidden = false;
  } else {
    els.setKeyLink.hidden = true;
  }
}

async function openSettings() {
  const s = loadLlmSettings();
  els.setProvider.innerHTML = config.providers.map((p) => `<option value="${p.id}">${escapeHtml(p.label)}</option>`).join("");
  els.setProvider.value = s?.provider || "openai";
  els.setKey.value = s?.apiKey || "";
  els.setModel.value = s?.model || "";
  els.setRemember.checked = isRemembered();
  const sp = loadSpeechSettings();
  els.setStt.value = sp.stt;
  els.setDgKey.value = sp.deepgramKey;
  els.setElKey.value = sp.elevenKey;
  renderVoiceOptions(loadVoice());
  if (sp.elevenKey) loadElevenVoices(sp.elevenKey).then(() => renderVoiceOptions(els.setVoice.value));
  // Adding a key is a strong hint: switch to that engine (still changeable before saving).
  els.setDgKey.oninput = () => {
    if (!els.setDgKey.value.trim()) return;
    els.setStt.value = "deepgram";
    if (els.setVoice.value === "browser") els.setVoice.value = DEFAULT_DEEPGRAM_VOICE;
  };
  els.setElKey.onchange = () => {
    const key = els.setElKey.value.trim();
    if (!key) return;
    if (!els.setVoice.value.startsWith("el:")) els.setVoice.value = DEFAULT_ELEVEN_VOICE;
    loadElevenVoices(key).then(() => renderVoiceOptions(els.setVoice.value));
  };
  syncProviderFields();
  syncKeyBadges();
  els.setLiveNote.classList.toggle("hidden", !session?.active);
  els.settingsDialog.showModal();
  const result = await new Promise((r) => els.settingsDialog.addEventListener("close", () => r(els.settingsDialog.returnValue), { once: true }));
  if (result === "save") {
    const provider = els.setProvider.value;
    const isDemo = provider === "demo";
    saveLlmSettings(
      { provider, apiKey: isDemo ? "" : els.setKey.value.trim(), model: isDemo ? "" : els.setModel.value.trim() },
      els.setRemember.checked,
    );
    saveVoice(els.setVoice.value);
    saveSpeechSettings(
      { stt: els.setStt.value, deepgramKey: els.setDgKey.value.trim(), elevenKey: els.setElKey.value.trim() },
      els.setRemember.checked,
    );
    setBanner("");
  } else if (result === "clear") {
    clearLlmSettings();
  }
  renderSettingsLabel();
  return result === "save";
}

async function startCall() {
  setBanner("");
  if (!hasUsableLlm() && !(await openSettings())) {
    setBanner("Add an API key (or choose the scripted demo) in AI settings to start a call.");
    return;
  }
  if (!(await ensureAccessCode())) return;
  const speech = loadSpeechSettings();
  const { stt, tts } = createSpeechProviders(agent.languages.find((l) => l.code === agent.default_language).speech_locale, {
    voice: effectiveVoice(),
    getHeaders: () => ({ ...llmHeaders(), ...(sessionStorage.getItem("demoCode") ? { "X-Demo-Code": sessionStorage.getItem("demoCode") } : {}) }),
    onFallback: (why) => setBanner(`Natural voice unavailable (${why}). Using the browser voice.`),
    stt: effectiveStt(speech),
    deepgramKey: speech.deepgramKey,
    elevenKey: speech.elevenKey,
    getStream: () => orb.stream,
    onSttFallback: (why) => setBanner(`Deepgram unavailable (${why}). Using the browser's speech recognition.`),
  });
  session = new VoiceSession({ agent, stt, tts, orb, ui, getAccessCode: () => sessionStorage.getItem("demoCode"), getHeaders: () => llmHeaders() });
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
  els.avatar.textContent = agent.persona.name[0];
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
  const syncTools = () => els.log.classList.toggle("hide-tools", !els.showTools.checked);
  els.showTools.addEventListener("change", syncTools);
  syncTools();
  setupEyeButtons();
  els.setProvider.addEventListener("change", syncProviderFields);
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
    els.connChip.innerHTML = `<span class="dot bg-emerald-500" aria-hidden="true"></span> Connected • ${escapeHtml(location.host)}`;
    els.connChip.className = "chip shrink-0 whitespace-nowrap border-emerald-300 bg-emerald-50 text-emerald-800";
  } catch (err) {
    els.connChip.innerHTML = '<span class="dot bg-rose-500" aria-hidden="true"></span> Server unreachable';
    els.connChip.className = "chip shrink-0 whitespace-nowrap border-rose-300 bg-rose-50 text-rose-800";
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
}

boot();
