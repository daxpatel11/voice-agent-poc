// "Test via phone call" card. Two ways to place the call:
//   - your own Twilio (Connectors → Telephony): the browser sends your Twilio, Deepgram and LLM keys
//     with "Call my phone"; outbound only.
//   - the server's line (TWILIO_* env on the server): shows its dial-in number; calls allowlisted numbers.
// The call itself runs on the server (voice_agent/phone.py); the browser only starts it.
import { getJSON } from "./api.js";

const $ = (id) => document.getElementById(id);

function pretty(e164) {
  const us = /^\+1(\d{3})(\d{3})(\d{4})$/.exec(e164);
  return us ? `+1 (${us[1]}) ${us[2]}-${us[3]}` : e164;
}

const CHIPS = {
  live: ['<span class="dot bg-emerald-500" aria-hidden="true"></span> Live', "border-emerald-300 bg-emerald-50 text-emerald-800"],
  setup: ['<span class="dot bg-amber-500" aria-hidden="true"></span> Set up', "border-amber-300 bg-amber-50 text-amber-900"],
};

/**
 * getTelephony() -> {sid, token, from, deepgramKey, voice, headers} from the user's connectors, or null.
 * getAccessCode(needed) -> code ("" if none needed), or null if the user cancelled.
 * Returns refresh(), to call after the connectors change.
 */
export function initPhone({ getAgentId, getAccessCode, onAccessDenied, getTelephony, openTelephony }) {
  const els = {
    chip: $("phone-soon"), number: $("phone-number"), copy: $("phone-copy"), input: $("phone-input"),
    call: $("phone-call-btn"), line: $("phone-line-text"), msg: $("phone-msg"), dialin: $("phone-dialin-text"), setup: $("phone-setup"),
  };
  const show = (text, ok) => {
    els.msg.textContent = text;
    els.msg.className = `mt-2 text-xs ${ok ? "text-emerald-700" : "text-rose-700"}`;
  };
  let status = null;
  let mode = null; // "byok" | "server" | null
  let shownNumber = "";
  let setupStage = "telephony";

  function render() {
    const tel = getTelephony();
    let chip = "setup";
    let line = "Phone line status: Not connected";
    let dialin = "Dial in from any phone to talk with Natalie";
    let setup = "";
    setupStage = "telephony";
    mode = null;
    shownNumber = "";
    if (tel) {
      shownNumber = tel.from;
      dialin = "Outbound only: this number calls you";
      if (!status?.byok) {
        line = "Your Twilio · needs a public URL";
        setup = "Deploy this app (e.g. Render) so Twilio can reach it";
      } else if (!tel.deepgramKey) {
        line = "Your Twilio · needs a Deepgram key";
        setup = "Add a Deepgram key in Connectors → ASR / STT";
        setupStage = "stt";
      } else {
        mode = "byok";
        chip = "live";
        line = "Phone line status: Connected (your Twilio)";
      }
    } else if (status?.enabled) {
      shownNumber = status.number;
      chip = "live";
      line = "Phone line status: Connected (Twilio)";
      if (status.outbound) mode = "server";
    } else {
      setup = "Add Twilio in Connectors → Telephony";
    }
    els.chip.innerHTML = CHIPS[chip][0];
    els.chip.className = `chip shrink-0 font-semibold ${CHIPS[chip][1]}`;
    els.number.textContent = shownNumber ? pretty(shownNumber) : "+1 (•••) •••-••••";
    els.number.parentElement.classList.toggle("text-slate-900", Boolean(shownNumber));
    els.number.parentElement.classList.toggle("text-slate-500", !shownNumber);
    els.copy.disabled = !shownNumber;
    els.dialin.textContent = dialin;
    els.line.textContent = line;
    els.setup.textContent = setup;
    els.setup.hidden = !setup;
    els.input.disabled = !mode;
    els.call.disabled = !mode;
  }

  els.copy.addEventListener("click", () => shownNumber && navigator.clipboard?.writeText(shownNumber));
  els.setup.addEventListener("click", () => openTelephony?.(setupStage));
  els.call.addEventListener("click", async () => {
    const to = els.input.value.trim();
    if (!to) return show("Enter your phone number with country code, e.g. +91…", false);
    const tel = mode === "byok" ? getTelephony() : null;
    // The server line always needs the access code; your own Twilio only when it falls back to the server's LLM.
    const code = await getAccessCode(mode === "server" || !Object.keys(tel?.headers || {}).length);
    if (code === null) return;
    els.call.disabled = true;
    show("Calling…", true);
    try {
      const headers = { "Content-Type": "application/json" };
      if (code) headers["X-Demo-Code"] = code;
      const body = { to, agent_id: getAgentId() };
      if (tel) {
        Object.assign(headers, tel.headers, {
          "X-Twilio-Sid": tel.sid, "X-Twilio-Token": tel.token, "X-Twilio-From": tel.from, "X-Deepgram-Key": tel.deepgramKey,
        });
        if (tel.voice) body.voice = tel.voice;
      }
      const res = await fetch("/api/phone/call", { method: "POST", headers, body: JSON.stringify(body) });
      const data = await res.json().catch(() => ({}));
      if (res.status === 401) onAccessDenied?.();
      if (!res.ok) throw new Error(data.detail || res.statusText);
      show("Ringing your phone now. Answer to talk with the agent.", true);
    } catch (err) {
      show(err.message, false);
    } finally {
      setTimeout(() => (els.call.disabled = !mode), 5000);
    }
  });

  render();
  getJSON("/api/phone/status")
    .then((s) => {
      status = s;
      render();
    })
    .catch(() => {});
  return render;
}
