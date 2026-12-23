import { getJSON } from "./api.js";
import {
  clearLlmSettings, isRemembered, llmHeaders, loadLlmSettings, loadVoice, openAiVoiceAvailable, saveLlmSettings, saveVoice,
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
};

const ICONS = {
  cart: '<path d="M3 4h2l2.4 10.2a1 1 0 0 0 1 .8h8.9a1 1 0 0 0 1-.8L20 7H6.2"/><circle cx="9" cy="19" r="1.4"/><circle cx="17" cy="19" r="1.4"/>',
  bag: '<path d="M6 8h12l-1 12H7L6 8z"/><path d="M9 8V6a3 3 0 0 1 6 0v2"/>',
  agent: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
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
  els.callBtn.textContent = !active ? (session?.ended ? "Start again" : "Start Speaking") : paused ? "Resume" : "Pause";
  els.callBtn.setAttribute("aria-label", !active ? `Start a call with ${agent.persona.name}` : paused ? "Resume call" : "Pause call");
  els.callBtn.setAttribute("aria-pressed", active && !paused ? "true" : "false");
  els.endBtn.classList.toggle("hidden", !active);
  els.timer.classList.toggle("hidden", !active && !session?.ended);
  els.input.disabled = els.send.disabled = !active;
  els.lang.classList.toggle("hidden", !active);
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
    if (!els.showTools.checked) return;
    const summary = {
      get_cart: () => `looked up cart: ${ev.result.items?.map((i) => i.short_name).join(", ") || "empty"}${ev.result.total ? ` · $${ev.result.total.toFixed(2)}` : ""}`,
      get_offer: () => (ev.result.found ? `found offer: $${ev.result.instant_savings} off${ev.result.free_shipping ? " + free shipping" : ""}` : "no offer"),
      search_products: () => `"${ev.args.query}" → ${ev.result.results?.map((r) => r.name).join(", ") || "no matches"}`,
      add_item_to_cart: () => (ev.result.ok ? `added ${ev.result.added.quantity} × ${ev.result.added.name} · cart $${ev.result.cart.total.toFixed(2)}` : ev.result.message),
      modify_cart: () => (ev.result.ok ? (ev.result.removed ? `removed ${ev.result.removed.name}` : `updated to ${ev.result.updated.quantity} × ${ev.result.updated.name}`) + ` · cart $${ev.result.cart.total.toFixed(2)}` : ev.result.message),
      get_recommendations: () => `suggest: ${ev.result.results?.map((r) => r.name).join(", ") || "none"}`,
      place_order: () => (ev.result.ok ? `order ${ev.result.order_id} placed (demo) · $${ev.result.total.toFixed(2)} · ${ev.result.fulfillment}, ${ev.result.delivery_estimate}` : `order failed: ${ev.result.message}`),
      end_call: () => `ending call (${ev.args.reason || "completed"})`,
      handoff_to_human: () => "handing off to a human agent",
    }[ev.name];
    systemLine(`⚙ ${ev.name} · ${summary ? summary() : "done"}`);
  },
  onState(state) {
    const l = agent.languages.find((x) => x.code === state.language);
    els.lang.textContent = l ? l.name : state.language;
    if (state.handoff) setBanner("A human colleague will call you back shortly.");
  },
  onTurnMetrics(timing) {
    pipeline.add(timing);
  },
  onBargeIn() {
    systemLine("(interrupted)", "guard");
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
  return v !== "browser" && openAiVoiceAvailable(config.server_tts_available) ? v : "browser";
}

function renderSettingsLabel() {
  const s = loadLlmSettings();
  const p = config.providers.find((x) => x.id === s?.provider);
  if (p && Object.keys(llmHeaders(s)).length) {
    els.settingsLabel.textContent = p.needs_key ? `${p.label.replace(/ \(.*\)/, "")} · ${s.model || p.default_model}` : "Scripted demo";
  } else {
    els.settingsLabel.textContent = config.server_llm_available ? "AI settings" : "Add API key";
  }
  const v = effectiveVoice();
  els.settingsLabel.textContent += v === "browser" ? " · browser voice" : ` · ${v[0].toUpperCase() + v.slice(1)} voice`;
}

function syncProviderFields() {
  const p = config.providers.find((x) => x.id === els.setProvider.value);
  const needsKey = p?.needs_key !== false;
  els.setKeyRow.hidden = !needsKey;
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
  const cap = (v) => v[0].toUpperCase() + v.slice(1);
  els.setVoice.innerHTML =
    '<option value="browser">Browser voice (free)</option>' +
    (config.tts_voices || []).map((v) => `<option value="${v}">OpenAI · ${cap(v)}${v === "nova" ? " (natural, recommended)" : ""}</option>`).join("");
  els.setVoice.value = loadVoice();
  syncProviderFields();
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
  const { stt, tts } = createSpeechProviders(agent.languages.find((l) => l.code === agent.default_language).speech_locale, {
    voice: effectiveVoice(),
    getHeaders: () => ({ ...llmHeaders(), ...(sessionStorage.getItem("demoCode") ? { "X-Demo-Code": sessionStorage.getItem("demoCode") } : {}) }),
    onFallback: (why) => setBanner(`Natural voice unavailable (${why}). Using the browser voice.`),
  });
  session = new VoiceSession({ agent, stt, tts, orb, ui, getAccessCode: () => sessionStorage.getItem("demoCode"), getHeaders: () => llmHeaders() });
  agentBubbles = new Map();
  pipeline.clear();
  els.log.innerHTML = "";
  els.heading.textContent = "Live transcript";
  els.lang.textContent = agent.languages.find((l) => l.code === agent.default_language).name;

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
  setBanner("");
  showIllustrative();
  renderControls();
}

// ---------- boot ----------------------------------------------------------------

async function boot() {
  orb = new Orb($("orb"));
  pipeline = new PipelineView({ list: $("pipeline-list"), summary: $("pipeline-summary"), empty: $("pipeline-empty") });
  els.callBtn.addEventListener("click", onCallButton);
  els.endBtn.addEventListener("click", () => session?.end("user"));
  els.settingsBtn.addEventListener("click", () => openSettings());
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
}

boot();
