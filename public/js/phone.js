// "Test via phone call" card: shows the Twilio number and places an outbound "call my phone" call.
// The call itself runs entirely on the server (voice_agent/phone.py); the browser only starts it.
import { getJSON } from "./api.js";

const $ = (id) => document.getElementById(id);

function pretty(e164) {
  const us = /^\+1(\d{3})(\d{3})(\d{4})$/.exec(e164);
  return us ? `+1 (${us[1]}) ${us[2]}-${us[3]}` : e164;
}

export async function initPhone({ getAgentId, getAccessCode, onAccessDenied }) {
  const els = {
    soon: $("phone-soon"), number: $("phone-number"), copy: $("phone-copy"), input: $("phone-input"),
    call: $("phone-call-btn"), line: $("phone-line-text"), msg: $("phone-msg"),
  };
  const show = (text, ok) => {
    els.msg.textContent = text;
    els.msg.className = `mt-2 text-xs ${ok ? "text-emerald-700" : "text-rose-700"}`;
  };

  let status;
  try {
    status = await getJSON("/api/phone/status");
  } catch {
    return;
  }
  if (!status.enabled) {
    els.line.textContent = "Phone line status: Not configured";
    return;
  }
  els.soon.innerHTML = '<span class="dot bg-emerald-500" aria-hidden="true"></span> Live';
  els.soon.className = "chip shrink-0 border-emerald-300 bg-emerald-50 font-semibold text-emerald-800";
  els.number.textContent = pretty(status.number);
  els.number.parentElement.classList.replace("text-slate-500", "text-slate-900");
  els.line.textContent = "Phone line status: Connected (Twilio)";
  els.copy.disabled = false;
  els.copy.addEventListener("click", () => navigator.clipboard?.writeText(status.number));

  if (!status.outbound) return;
  els.input.disabled = false;
  els.call.disabled = false;
  els.call.addEventListener("click", async () => {
    const to = els.input.value.trim();
    if (!to) return show("Enter your phone number with country code, e.g. +91…", false);
    const code = await getAccessCode();
    if (code === null) return;
    els.call.disabled = true;
    show("Calling…", true);
    try {
      const headers = { "Content-Type": "application/json" };
      if (code) headers["X-Demo-Code"] = code;
      const res = await fetch("/api/phone/call", { method: "POST", headers, body: JSON.stringify({ to, agent_id: getAgentId() }) });
      const body = await res.json().catch(() => ({}));
      if (res.status === 401) onAccessDenied?.();
      if (!res.ok) throw new Error(body.detail || res.statusText);
      show("Ringing your phone now. Answer to talk with the agent.", true);
    } catch (err) {
      show(err.message, false);
    } finally {
      setTimeout(() => (els.call.disabled = false), 5000);
    }
  });
}
