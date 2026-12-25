// Streams a turn from POST /api/agents/{id}/turn (Server-Sent Events over a POST body via fetch).

/** Error from our backend API, carrying the HTTP status so the UI can show the right message. */
export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json();
}

export async function streamTurn(agentId, body, { signal, onEvent, accessCode, extraHeaders } = {}) {
  const headers = { "Content-Type": "application/json", ...(extraHeaders || {}) };
  if (accessCode) headers["X-Demo-Code"] = accessCode;
  const res = await fetch(`/api/agents/${encodeURIComponent(agentId)}/turn`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
    throw new ApiError(res.status, detail);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (line) onEvent(JSON.parse(line.slice(5).trim()));
    }
  }
}
