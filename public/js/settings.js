// User-supplied LLM settings ("bring your own key"). Kept only in this browser:
// sessionStorage by default (cleared when the tab closes), localStorage if the user ticks "Remember".

const KEY = "llmSettings";

export function loadLlmSettings() {
  const raw = sessionStorage.getItem(KEY) || localStorage.getItem(KEY);
  try {
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function saveLlmSettings(settings, remember) {
  clearLlmSettings();
  (remember ? localStorage : sessionStorage).setItem(KEY, JSON.stringify(settings));
}

export function clearLlmSettings() {
  for (const k of [KEY, CONN_KEY]) {
    sessionStorage.removeItem(k);
    localStorage.removeItem(k);
  }
  sessionStorage.removeItem(SPEECH_KEY);
  localStorage.removeItem(SPEECH_KEY);
}

// Streaming speech keys (Deepgram STT, ElevenLabs TTS). Same storage rules as the LLM key; these keys are
// only ever sent from the browser directly to the vendor.
const SPEECH_KEY = "speechSettings";

export function loadSpeechSettings() {
  const raw = sessionStorage.getItem(SPEECH_KEY) || localStorage.getItem(SPEECH_KEY);
  try {
    return { stt: "browser", deepgramKey: "", elevenKey: "", ...(raw ? JSON.parse(raw) : {}) };
  } catch {
    return { stt: "browser", deepgramKey: "", elevenKey: "" };
  }
}

export function saveSpeechSettings(settings, remember) {
  sessionStorage.removeItem(SPEECH_KEY);
  localStorage.removeItem(SPEECH_KEY);
  (remember ? localStorage : sessionStorage).setItem(SPEECH_KEY, JSON.stringify(settings));
}

/** "deepgram" only when chosen and a key is present. */
export function effectiveStt(settings = loadSpeechSettings()) {
  return settings.stt === "deepgram" && settings.deepgramKey ? "deepgram" : "browser";
}

// ElevenLabs premade voices (available on every plan). The settings dialog replaces this with the
// account's own voice list when the key allows it.
export const ELEVEN_VOICES = [
  { id: "cgSgspJ2msm6clMCkdW9", name: "Jessica", desc: "expressive, conversational" },
  { id: "EXAVITQu4vr4xnSDxMaL", name: "Sarah", desc: "soft, reassuring" },
  { id: "FGY2WhTYpPnrIDTdsKH5", name: "Laura", desc: "upbeat" },
  { id: "XrExE9yKIg1WjnnlVkGX", name: "Matilda", desc: "friendly, warm" },
  { id: "Xb7hH8MSUJpSbSDYk0k2", name: "Alice", desc: "confident, British" },
  { id: "nPczCjzI2devNBz1zQrb", name: "Brian", desc: "deep, male" },
  { id: "iP95p4xoKVk53GoZ742B", name: "Chris", desc: "casual, male" },
];
export const DEFAULT_ELEVEN_VOICE = `el:${ELEVEN_VOICES[0].id}`;

// Deepgram Aura-2 English voices (model ids). Uses the same Deepgram key as speech recognition.
export const DEEPGRAM_VOICES = [
  { id: "aura-2-thalia-en", name: "Thalia", desc: "female" },
  { id: "aura-2-andromeda-en", name: "Andromeda", desc: "female" },
  { id: "aura-2-helena-en", name: "Helena", desc: "female" },
  { id: "aura-2-asteria-en", name: "Asteria", desc: "female" },
  { id: "aura-2-luna-en", name: "Luna", desc: "female" },
  { id: "aura-2-apollo-en", name: "Apollo", desc: "male" },
  { id: "aura-2-orion-en", name: "Orion", desc: "male" },
];
export const DEFAULT_DEEPGRAM_VOICE = `dg:${DEEPGRAM_VOICES[0].id}`;

export function isRemembered() {
  return localStorage.getItem(KEY) !== null || localStorage.getItem(CONN_KEY) !== null;
}

// ---------- Connectors: one API key per vendor ----------------------------------------
// The dialog lets the user connect any number of vendors, then pick which one does each job
// (brain = LLM, ears = speech recognition, voice = text-to-speech). Nothing connected is fine:
// the scripted demo brain plus the browser's own speech is the default.
const CONN_KEY = "connectorKeys";

/** Speech-only vendors. LLM vendors come from the server's presets (/api/config providers). */
export const SPEECH_CONNECTORS = [
  { id: "deepgram", label: "Deepgram", caps: ["STT", "TTS"], blurb: "Nova-3 streaming recognition + Aura-2 voices", key_url: "https://console.deepgram.com/" },
  { id: "elevenlabs", label: "ElevenLabs", caps: ["TTS"], blurb: "Natural streaming voices", key_url: "https://elevenlabs.io/app/settings/api-keys" },
];

/** {vendorId: key}. Falls back to keys saved by older versions (llmSettings / speechSettings). */
export function loadConnectorKeys() {
  const llm = loadLlmSettings();
  const sp = loadSpeechSettings();
  const keys = { deepgram: sp.deepgramKey || "", elevenlabs: sp.elevenKey || "" };
  if (llm?.provider && llm.apiKey) keys[llm.provider] = llm.apiKey;
  try {
    const raw = sessionStorage.getItem(CONN_KEY) || localStorage.getItem(CONN_KEY);
    if (raw) Object.assign(keys, JSON.parse(raw));
  } catch {
    /* corrupt entry: use what we derived */
  }
  return keys;
}

/**
 * Saves the connected keys and the per-job choices. llmSettings / speechSettings are written too, so the
 * code that builds request headers and speech providers doesn't need to know about connectors.
 * llm: a provider preset id ("demo", "openai", ...) or "" for the server's own LLM.
 */
export function saveConnectors({ keys, llm, model, stt, voice }, remember) {
  const clean = Object.fromEntries(Object.entries(keys).filter(([, v]) => v));
  clearLlmSettings();
  const store = remember ? localStorage : sessionStorage;
  store.setItem(CONN_KEY, JSON.stringify(clean));
  if (llm) store.setItem(KEY, JSON.stringify({ provider: llm, apiKey: llm === "demo" ? "" : clean[llm] || "", model: llm === "demo" ? "" : model }));
  saveSpeechSettings({ stt, deepgramKey: clean.deepgram || "", elevenKey: clean.elevenlabs || "" }, remember);
  saveVoice(voice);
}

/** Headers that let /api/tts use the user's own OpenAI key, whichever LLM is the brain. */
export function openAiTtsHeaders(keys = loadConnectorKeys()) {
  return keys.openai ? { "X-LLM-Provider": "openai", "X-LLM-Key": keys.openai } : {};
}

/** Headers for /turn. Empty when the user hasn't configured anything (server config is used). */
export function llmHeaders(settings = loadLlmSettings()) {
  if (!settings?.provider) return {};
  if (settings.provider === "demo") return { "X-LLM-Provider": "demo" };
  if (!settings.apiKey) return {};
  const h = { "X-LLM-Provider": settings.provider, "X-LLM-Key": settings.apiKey };
  if (settings.model) h["X-LLM-Model"] = settings.model;
  return h;
}

// Voice preference (not secret): "browser", an OpenAI voice id, "el:<ElevenLabs voice id>" or "dg:<Deepgram model>". Default: a natural OpenAI voice when possible.
const VOICE_KEY = "ttsVoice";
export const DEFAULT_VOICE = "nova";

export function loadVoice() {
  return localStorage.getItem(VOICE_KEY) || DEFAULT_VOICE;
}

export function saveVoice(voice) {
  localStorage.setItem(VOICE_KEY, voice);
}

/** True if /api/tts can voice: the user has connected OpenAI, or the server has a key. */
export function openAiVoiceAvailable(serverTtsAvailable, keys = loadConnectorKeys()) {
  return Boolean(serverTtsAvailable) || Boolean(keys.openai);
}
