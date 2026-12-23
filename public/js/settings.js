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
  sessionStorage.removeItem(KEY);
  localStorage.removeItem(KEY);
}

export function isRemembered() {
  return localStorage.getItem(KEY) !== null;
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

// Voice preference (not secret): "browser" or an OpenAI voice id. Default: a natural OpenAI voice when possible.
const VOICE_KEY = "ttsVoice";
export const DEFAULT_VOICE = "nova";

export function loadVoice() {
  return localStorage.getItem(VOICE_KEY) || DEFAULT_VOICE;
}

export function saveVoice(voice) {
  localStorage.setItem(VOICE_KEY, voice);
}

/** True if /api/tts can voice: the user has their own OpenAI key, or the server has one. */
export function openAiVoiceAvailable(serverTtsAvailable, settings = loadLlmSettings()) {
  return Boolean(serverTtsAvailable) || (settings?.provider === "openai" && Boolean(settings.apiKey));
}
