"""Telephony: the same agent on a real phone line via Twilio Media Streams.

Phone ⇄ Twilio ⇄ WebSocket (μ-law 8 kHz, base64 JSON frames) ⇄ this server:
  - Deepgram Nova-3 live STT takes Twilio's μ-law audio as-is (no transcoding).
  - run_turn() is the exact same turn logic the browser uses (prompt, tools, guardrails).
  - Deepgram Aura-2 TTS returns μ-law 8 kHz, sent straight back to Twilio.

Unlike the browser path, the server holds the call state here: one WebSocket = one call, so the state
lives in memory for the life of the socket. This needs a long-lived process (Docker/uvicorn), not Vercel.

Endpoints:
  POST /api/phone/voice   Twilio "A call comes in" webhook (inbound) and answer URL (outbound) → TwiML
  WS   /api/phone/media   Twilio Media Stream for that call
  POST /api/phone/call    "Call my phone": outbound call on the server's line (allowlisted numbers) or on
                          the user's own Twilio account (keys sent from the browser's Telephony connector)
  GET  /api/phone/status  Whether the phone line is configured (for the UI)
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol
from urllib.parse import parse_qsl, urlencode
from xml.sax.saxutils import quoteattr

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from .agents import AgentConfig, load_agents
from .config import Settings, get_settings
from .llm import LLMProvider
from .repository import Repository
from .turn import Message, new_state, run_turn

log = logging.getLogger("voice_agent.phone")

DEEPGRAM_LISTEN_URL = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_SPEAK_URL = "https://api.deepgram.com/v1/speak"
TWILIO_API = "https://api.twilio.com/2010-04-01"
STREAM_TOKEN_TTL_S = 120  # the Media Stream must start within this long after the webhook answered
MAX_CALL_SECONDS = 10 * 60
HANGUP_GRACE_S = 20  # close even if Twilio never confirms the goodbye finished playing
E164 = re.compile(r"^\+[1-9]\d{7,14}$")

# Same idea as the browser (public/js/voice.js): acknowledgements said over the agent don't interrupt her.
BACKCHANNEL = {"ok", "okay", "yeah", "yea", "yes", "yep", "yup", "sure", "right", "alright", "cool", "uh", "huh", "um",
               "uhm", "mm", "hmm", "mhm", "mmhmm", "hm", "ah", "oh", "got", "it", "i", "see", "gotcha", "great", "fine"}


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower().replace("-", "")).split()


def is_backchannel(text: str) -> bool:
    words = _words(text)
    return 0 < len(words) <= 3 and all(w in BACKCHANNEL for w in words)


def mask_number(number: str) -> str:
    """Phone numbers are PII: logs keep only the last 4 digits."""
    return f"…{number[-4:]}" if number else ""


def normalize_number(raw: str) -> str:
    return re.sub(r"[\s\-().]", "", raw or "")


# ---------- Twilio request signing + per-call stream token -----------------------------------------------


def twilio_signature(url: str, params: dict[str, str], auth_token: str) -> str:
    """Twilio's X-Twilio-Signature: base64(HMAC-SHA1(token, url + sorted key/value pairs))."""
    payload = url + "".join(k + v for k, v in sorted(params.items()))
    return base64.b64encode(hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()).decode()


def make_stream_token(call_sid: str, secret: str, now: float | None = None) -> str:
    exp = str(int((now or time.time()) + STREAM_TOKEN_TTL_S))
    sig = hmac.new(secret.encode(), f"{call_sid}.{exp}".encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def verify_stream_token(token: str, call_sid: str, secret: str, now: float | None = None) -> bool:
    """The media WebSocket only accepts streams that our own webhook started, for that exact call."""
    exp, _, sig = (token or "").partition(".")
    if not exp.isdigit() or int(exp) < (now or time.time()):
        return False
    expected = hmac.new(secret.encode(), f"{call_sid}.{exp}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def connect_twiml(ws_url: str, params: dict[str, str]) -> str:
    parameters = "".join(f"<Parameter name={quoteattr(k)} value={quoteattr(v)} />" for k, v in params.items())
    # Nothing after <Connect>: when our server closes the stream (call ended), Twilio hangs up.
    return f'<?xml version="1.0" encoding="UTF-8"?><Response><Connect><Stream url={quoteattr(ws_url)}>{parameters}</Stream></Connect></Response>'


def phone_missing(settings: Settings) -> list[str]:
    required = {
        "TWILIO_ACCOUNT_SID": settings.twilio_account_sid,
        "TWILIO_AUTH_TOKEN": settings.twilio_auth_token,
        "TWILIO_PHONE_NUMBER": settings.twilio_phone_number,
        "PUBLIC_BASE_URL": settings.public_base_url,
        "DEEPGRAM_API_KEY": settings.deepgram_api_key,
    }
    missing = [name for name, value in required.items() if not value]
    if settings.llm_provider != "fake" and not settings.llm_api_key:
        missing.append("LLM_API_KEY")
    return missing


# ---------- Speech adapters (Deepgram) -----------------------------------------------------------------


class STTStream(Protocol):
    async def send(self, audio: bytes) -> None: ...
    def events(self) -> AsyncIterator[dict[str, Any]]: ...
    async def close(self) -> None: ...


TTSFn = Callable[[str], AsyncIterator[bytes]]


class DeepgramSTT:
    """Deepgram live transcription over a WebSocket. Emits {"type": "transcript", text, is_final, speech_final}
    and {"type": "utterance_end"}."""

    def __init__(self, ws):
        self._ws = ws

    @classmethod
    async def connect(cls, api_key: str) -> "DeepgramSTT":
        from websockets.asyncio.client import connect

        query = urlencode({
            "model": "nova-3", "language": "en-US", "encoding": "mulaw", "sample_rate": 8000, "channels": 1,
            "interim_results": "true", "endpointing": 300, "utterance_end_ms": 1000, "smart_format": "true",
        })
        ws = await connect(f"{DEEPGRAM_LISTEN_URL}?{query}", additional_headers={"Authorization": f"Token {api_key}"},
                           open_timeout=10)
        return cls(ws)

    async def send(self, audio: bytes) -> None:
        await self._ws.send(audio)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        async for raw in self._ws:
            msg = json.loads(raw)
            if msg.get("type") == "Results":
                alts = msg.get("channel", {}).get("alternatives") or [{}]
                yield {"type": "transcript", "text": (alts[0].get("transcript") or "").strip(),
                       "is_final": bool(msg.get("is_final")), "speech_final": bool(msg.get("speech_final"))}
            elif msg.get("type") == "UtteranceEnd":
                yield {"type": "utterance_end"}

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await self._ws.send(json.dumps({"type": "CloseStream"}))
            await self._ws.close()


class DeepgramTTS:
    """Deepgram Aura-2, streamed as raw μ-law 8 kHz: exactly what Twilio plays, so no transcoding."""

    def __init__(self, api_key: str, voice: str, client: httpx.AsyncClient | None = None):
        self._key, self._voice = api_key, voice
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0))

    async def __call__(self, text: str) -> AsyncIterator[bytes]:
        params = {"model": self._voice, "encoding": "mulaw", "sample_rate": 8000, "container": "none"}
        async with self._client.stream("POST", DEEPGRAM_SPEAK_URL, params=params, json={"text": text},
                                       headers={"Authorization": f"Token {self._key}"}) as resp:
            if resp.status_code != 200:
                log.warning("phone TTS failed: status=%s voice=%s", resp.status_code, self._voice)
                return
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk

    async def _force_hangup(self) -> None:
        if not self.hanging_up:
            self.hanging_up = True
            await self._hangup()

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------- One phone call -------------------------------------------------------------------------------


class PhoneCall:
    """The call loop on the server: STT events in, turns through run_turn, TTS audio out, barge-in.

    Twilio "mark" messages tell us which sentences actually finished playing, so when the caller
    interrupts, history records only what they heard (same "[interrupted by user]" contract as the browser).
    """

    def __init__(self, send: Callable[[dict[str, Any]], Awaitable[None]], hangup: Callable[[], Awaitable[None]],
                 agent: AgentConfig, llm: LLMProvider, repo: Repository, tts: TTSFn, call_label: str = ""):
        self._send, self._hangup = send, hangup
        self.agent, self.llm, self.repo, self.tts = agent, llm, repo, tts
        self.state = new_state(agent)
        self.label = call_label or self.state.call_id
        self.history: list[Message] = []
        self.gen = 0  # bumps on every barge-in; audio and marks from older generations are dropped
        self.spoken: list[str] = []  # sentences of the current reply already sent to Twilio
        self.heard = 0  # how many of them Twilio confirmed finished playing
        self.reply_msg: Message | None = None
        self.turn_user = ""
        self.turn_task: asyncio.Task | None = None
        self.finals: list[str] = []  # caller's finalized words since the last turn started
        self.carry = ""  # caller text of a turn they cut off before hearing anything
        self.pending_ack = ""  # "yes" said over a question; answered once she finishes
        self.hanging_up = False

    # -- state helpers

    @property
    def playing(self) -> bool:
        return self.heard < len(self.spoken)

    @property
    def busy(self) -> bool:
        return self.playing or bool(self.turn_task and not self.turn_task.done())

    # -- inputs

    def start(self) -> None:
        self._start_turn("")  # agent speaks first

    async def on_transcript(self, text: str, is_final: bool, speech_final: bool) -> None:
        if not text:
            if speech_final:
                await self._end_of_utterance()
            return
        if self.busy and not self.hanging_up:
            if is_backchannel(text):
                if is_final and self.spoken and self.spoken[-1].rstrip().endswith("?"):
                    self.pending_ack = text  # "yes" to her question: answer it once she's done talking
                return
            if is_final or len(_words(text)) >= 2:
                await self.interrupt()
        if is_final:
            self.finals.append(text)
            if speech_final:
                await self._end_of_utterance()

    async def on_utterance_end(self) -> None:
        await self._end_of_utterance()

    async def on_mark(self, name: str) -> None:
        gen, _, idx = name.partition(":")
        if gen != str(self.gen) or not idx.isdigit():
            return
        self.heard = max(self.heard, int(idx))
        await self._after_playback()

    # -- turn handling

    async def _end_of_utterance(self) -> None:
        if not self.finals or self.hanging_up:
            return
        text = " ".join([self.carry, *self.finals]).strip()
        self.finals, self.carry, self.pending_ack = [], "", ""
        if self.busy:
            await self.interrupt()
        self._start_turn(text)

    def _start_turn(self, user_text: str) -> None:
        self.turn_task = asyncio.create_task(self._run_turn(user_text))

    async def _run_turn(self, user_text: str) -> None:
        prior = list(self.history)
        if user_text:
            self.history.append(Message(role="user", content=user_text))
        self.reply_msg = Message(role="assistant", content="")
        self.history.append(self.reply_msg)
        self.turn_user, self.spoken, self.heard = user_text, [], 0
        gen = self.gen
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for ev in run_turn(self.agent, self.state, prior, user_text, self.llm, self.repo):
                    if ev["type"] == "sentence":
                        await queue.put(ev["text"])
                    elif ev["type"] == "user_redacted" and user_text:
                        self.history[-2].content = ev["text"]
                    elif ev["type"] == "tool":
                        log.info("phone call %s tool=%s", self.label, ev["name"])
                    elif ev["type"] == "metrics":
                        log.info("phone call %s first_sentence_ms=%s", self.label, ev["first_sentence_ms"])
            finally:
                await queue.put(None)

        async def speak() -> None:
            while (sentence := await queue.get()) is not None:
                await self._say(sentence, gen)

        await asyncio.gather(produce(), speak())
        if not self.reply_msg.content:
            self.history.remove(self.reply_msg)
        if self.state.ended:
            asyncio.get_running_loop().call_later(HANGUP_GRACE_S, lambda: asyncio.ensure_future(self._force_hangup()))
        await self._after_playback(turn_done=True)

    async def _say(self, sentence: str, gen: int) -> None:
        async for chunk in self.tts(sentence):
            if gen != self.gen:
                return
            await self._send({"event": "media", "media": {"payload": base64.b64encode(chunk).decode()}})
        if gen != self.gen:
            return
        self.spoken.append(sentence)
        if self.reply_msg is not None:
            self.reply_msg.content = " ".join(self.spoken)
        await self._send({"event": "mark", "mark": {"name": f"{gen}:{len(self.spoken)}"}})

    async def interrupt(self) -> None:
        """Caller talked over the agent: stop audio now, cancel the turn, keep only what they heard."""
        task = self.turn_task
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.gen += 1
        await self._send({"event": "clear"})
        heard = " ".join(self.spoken[: self.heard])
        if self.reply_msg is not None and self.reply_msg in self.history:
            if heard:
                if self.heard < len(self.spoken) or (task and task.cancelled()):
                    self.reply_msg.content = f"{heard} … [interrupted by user]"
            else:
                self.history.remove(self.reply_msg)
                if self.turn_user and self.history and self.history[-1].role == "user":
                    self.history.pop()  # they never heard a reply: fold their words into the next turn
                    self.carry = self.turn_user
        self.spoken, self.heard, self.reply_msg = [], 0, None
        log.info("phone call %s barge-in", self.label)

    async def _after_playback(self, turn_done: bool = False) -> None:
        if self.playing or (not turn_done and self.busy):
            return
        if self.state.ended and not self.hanging_up:
            self.hanging_up = True
            await self._hangup()
        elif self.pending_ack:
            ack, self.pending_ack = self.pending_ack, ""
            self._start_turn(ack)

    async def _force_hangup(self) -> None:
        if not self.hanging_up:
            self.hanging_up = True
            await self._hangup()

    async def aclose(self) -> None:
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.turn_task


# ---------- FastAPI routes -------------------------------------------------------------------------------
#
# Two ways to place a call:
#   - Server line: TWILIO_* / DEEPGRAM_API_KEY in the server env. Inbound + outbound (allowlisted numbers).
#   - Bring your own key (BYOK): the browser sends the user's own Twilio, Deepgram and LLM keys with
#     "Call my phone". Outbound only. The keys live in this process's memory for that one call
#     (PendingCall), are never logged or written anywhere, and are dropped when the call ends or expires.

STTFactory = Callable[[str], Awaitable[STTStream]]  # deepgram key -> live STT stream
TTSFactory = Callable[[str, str], TTSFn]  # (deepgram key, voice) -> TTS function

SID_RE = re.compile(r"^AC[0-9a-f]{32}$")
VOICE_RE = re.compile(r"^aura-2-[a-z]+-[a-z]{2}$")
PENDING_TTL_S = 5 * 60  # time for the callee to answer
MAX_PENDING = 20


@dataclass
class PendingCall:
    """A BYOK call between "Call my phone" and the end of its media stream. Holds the user's keys in memory only."""
    auth_token: str
    deepgram_key: str
    llm: LLMProvider
    agent_id: str
    voice: str
    expires: float
    call_sid: str = ""

    def __repr__(self) -> str:  # never let keys reach a log line or traceback
        return f"PendingCall(agent_id={self.agent_id!r}, call_sid=…{self.call_sid[-8:]})"


_pending: dict[str, PendingCall] = {}


def _prune_pending(now: float | None = None) -> None:
    now = now or time.time()
    for pid in [k for k, v in _pending.items() if v.expires < now]:
        _pending.pop(pid, None)


def get_phone_llm(settings: Settings = Depends(get_settings)) -> LLMProvider:
    from .app import _build_llm  # lazy: app imports this module

    return _build_llm(settings)


def get_phone_repo(settings: Settings = Depends(get_settings)) -> Repository:
    from .app import _build_repo

    return _build_repo(settings.data_dir)


def get_stt_factory() -> STTFactory:
    return DeepgramSTT.connect


def get_tts_factory() -> TTSFactory:
    return lambda key, voice: DeepgramTTS(key, voice)


def get_twilio_transport() -> httpx.AsyncBaseTransport | None:  # overridden in tests
    return None


class CallRequest(BaseModel):
    to: str
    agent_id: str | None = None
    voice: str | None = None  # Deepgram Aura-2 model for BYOK calls


def _agent(settings: Settings, agent_id: str | None) -> AgentConfig:
    agents = load_agents(settings.agents_dir)
    agent = agents.get(agent_id or settings.phone_agent_id) or next(iter(agents.values()))
    return agent


router = APIRouter(prefix="/api/phone")


@router.get("/status")
def status(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    missing = phone_missing(settings)
    return {
        "enabled": not missing,
        "number": settings.twilio_phone_number if not missing else "",
        "outbound": not missing and bool(settings.phone_allowed_numbers),
        "missing": missing,
        # BYOK only needs Twilio to be able to reach this server.
        "byok": bool(settings.public_base_url),
    }


@router.post("/voice")
async def voice_webhook(request: Request, settings: Settings = Depends(get_settings),
                        x_twilio_signature: str | None = Header(default=None)) -> Response:
    pid = request.query_params.get("pc")
    if pid:
        _prune_pending()
        pending = _pending.get(pid)
        if not pending or not settings.public_base_url:
            raise HTTPException(404, "Unknown or expired call")
        auth_token = pending.auth_token
    else:
        if phone_missing(settings):
            raise HTTPException(503, "Phone line is not configured")
        auth_token = settings.twilio_auth_token
    params = dict(parse_qsl((await request.body()).decode()))
    url = settings.public_base_url + request.url.path + (f"?{request.url.query}" if request.url.query else "")
    expected = twilio_signature(url, params, auth_token)
    if not hmac.compare_digest(x_twilio_signature or "", expected):
        log.warning("phone webhook rejected: bad Twilio signature")
        raise HTTPException(403, "Invalid Twilio signature")
    call_sid = params.get("CallSid", "")
    if pid:
        pending.call_sid = call_sid
    agent = _agent(settings, pending.agent_id if pid else request.query_params.get("agent"))
    ws_url = re.sub(r"^http", "ws", settings.public_base_url) + "/api/phone/media"
    log.info("phone call %s %s from=%s to=%s agent=%s byok=%s", call_sid[-8:], params.get("Direction", "?"),
             mask_number(params.get("From", "")), mask_number(params.get("To", "")), agent.id, bool(pid))
    stream_params = {"agent": agent.id, "token": make_stream_token(call_sid, settings.state_secret)}
    if pid:
        stream_params["pc"] = pid
    return Response(connect_twiml(ws_url, stream_params), media_type="application/xml")


async def _place_call(transport, sid: str, token: str, to: str, from_: str, answer_url: str) -> dict[str, str]:
    async with httpx.AsyncClient(transport=transport, timeout=15) as client:
        resp = await client.post(
            f"{TWILIO_API}/Accounts/{sid}/Calls.json",
            data={"To": to, "From": from_, "Url": answer_url, "Method": "POST"},
            auth=(sid, token),
        )
    if resp.status_code >= 300:
        detail = ""
        with contextlib.suppress(Exception):
            detail = resp.json().get("message", "")
        log.warning("outbound call to %s failed: status=%s", mask_number(to), resp.status_code)
        if resp.status_code == 401:
            raise HTTPException(502, "Twilio rejected the Account SID / Auth Token. Check them in Connectors → Telephony.")
        raise HTTPException(502, f"Twilio refused the call: {detail or resp.status_code}")
    body = resp.json()
    return {"call_sid": body.get("sid", ""), "status": body.get("status", "")}


@router.post("/call")
async def call_me(
    req: CallRequest,
    settings: Settings = Depends(get_settings),
    transport=Depends(get_twilio_transport),
    x_demo_code: str | None = Header(default=None),
    x_twilio_sid: str | None = Header(default=None),
    x_twilio_token: str | None = Header(default=None),
    x_twilio_from: str | None = Header(default=None),
    x_deepgram_key: str | None = Header(default=None),
    x_llm_provider: str | None = Header(default=None),
    x_llm_key: str | None = Header(default=None),
    x_llm_model: str | None = Header(default=None),
) -> dict[str, str]:
    to = normalize_number(req.to)
    if not E164.match(to):
        raise HTTPException(400, "Enter the number in international format, e.g. +919876543210")
    agent = _agent(settings, req.agent_id)

    if x_twilio_sid or x_twilio_token:
        return await _byok_call(req, to, agent, settings, transport, x_demo_code, x_twilio_sid, x_twilio_token,
                                x_twilio_from, x_deepgram_key, x_llm_provider, x_llm_key, x_llm_model)

    if missing := phone_missing(settings):
        raise HTTPException(503, f"Phone line is not configured (missing {', '.join(missing)})")
    if settings.demo_access_code and not hmac.compare_digest(x_demo_code or "", settings.demo_access_code):
        raise HTTPException(401, "Invalid or missing demo access code")
    # Outbound calls need consent (TCPA/TRAI): the server's own line only calls numbers the operator allowed.
    if to not in settings.phone_allowed_numbers:
        raise HTTPException(403, "This demo can only call numbers on its allowlist (PHONE_ALLOWED_NUMBERS).")
    answer_url = f"{settings.public_base_url}/api/phone/voice?{urlencode({'agent': agent.id})}"
    result = await _place_call(transport, settings.twilio_account_sid, settings.twilio_auth_token, to,
                               settings.twilio_phone_number, answer_url)
    log.info("outbound call %s to=%s agent=%s", result["call_sid"][-8:], mask_number(to), agent.id)
    return result


async def _byok_call(req, to, agent, settings, transport, demo_code, sid, token, from_, dg_key,
                     llm_provider, llm_key, llm_model) -> dict[str, str]:
    """Outbound call on the user's own Twilio account, with their own speech and LLM keys."""
    from .app import get_llm, _uses_own_llm  # lazy: app imports this module

    if not settings.public_base_url:
        raise HTTPException(503, "Phone calls need this app on a public HTTPS URL (e.g. Render), so Twilio can reach it.")
    sid, token, from_ = (sid or "").strip(), (token or "").strip(), normalize_number(from_ or "")
    if not SID_RE.match(sid) or not token:
        raise HTTPException(400, "Enter your Twilio Account SID (AC…) and Auth Token in Connectors → Telephony.")
    if not E164.match(from_):
        raise HTTPException(400, "Enter your Twilio phone number in international format in Connectors → Telephony.")
    if not (dg_key or "").strip():
        raise HTTPException(400, "Phone calls use Deepgram for speech. Add a Deepgram key in Connectors.")
    # The server's own LLM key is still protected by the access code; the user's own key or the demo is not.
    if settings.demo_access_code and not _uses_own_llm(llm_provider, llm_key) and not hmac.compare_digest(
        demo_code or "", settings.demo_access_code
    ):
        raise HTTPException(401, "Invalid or missing demo access code")
    llm = get_llm(settings, llm_provider, llm_key, llm_model)
    voice = req.voice if req.voice and VOICE_RE.match(req.voice) else settings.phone_tts_voice

    _prune_pending()
    if len(_pending) >= MAX_PENDING:
        raise HTTPException(429, "Too many calls in progress. Try again in a few minutes.")
    pid = secrets.token_urlsafe(16)
    _pending[pid] = PendingCall(auth_token=token, deepgram_key=dg_key.strip(), llm=llm, agent_id=agent.id,
                                voice=voice, expires=time.time() + PENDING_TTL_S)
    answer_url = f"{settings.public_base_url}/api/phone/voice?{urlencode({'pc': pid})}"
    try:
        result = await _place_call(transport, sid, token, to, from_, answer_url)
    except HTTPException:
        _pending.pop(pid, None)
        raise
    log.info("outbound call %s to=%s agent=%s byok=True provider_id=%s model=%s", result["call_sid"][-8:],
             mask_number(to), agent.id, getattr(llm, "provider_id", "?"), getattr(llm, "model", "?"))
    return result


@router.websocket("/media")
async def media_stream(ws: WebSocket, settings: Settings = Depends(get_settings),
                       server_llm: LLMProvider = Depends(get_phone_llm), repo: Repository = Depends(get_phone_repo),
                       stt_factory: STTFactory = Depends(get_stt_factory),
                       tts_factory: TTSFactory = Depends(get_tts_factory)) -> None:
    await ws.accept()
    start: dict[str, Any] | None = None
    with contextlib.suppress(WebSocketDisconnect, asyncio.TimeoutError):
        async with asyncio.timeout(10):
            while start is None:
                msg = json.loads(await ws.receive_text())
                if msg.get("event") == "start":
                    start = msg["start"]
    if start is None:
        await ws.close(1008)
        return
    params = start.get("customParameters") or {}
    call_sid = start.get("callSid", "")
    if not verify_stream_token(params.get("token", ""), call_sid, settings.state_secret):
        log.warning("phone media stream rejected: bad token")
        await ws.close(1008)
        return
    if pid := params.get("pc"):
        pending = _pending.pop(pid, None)  # one stream per BYOK call; the keys leave the registry here
        if not pending or pending.call_sid != call_sid:
            log.warning("phone media stream rejected: unknown BYOK call")
            await ws.close(1008)
            return
        llm, dg_key, voice, agent_id = pending.llm, pending.deepgram_key, pending.voice, pending.agent_id
    else:
        llm, dg_key, voice, agent_id = server_llm, settings.deepgram_api_key, settings.phone_tts_voice, params.get("agent")
    stream_sid = start.get("streamSid", "")
    agent = _agent(settings, agent_id)
    tts = tts_factory(dg_key, voice)
    send_lock = asyncio.Lock()
    closed = asyncio.Event()

    async def send(msg: dict[str, Any]) -> None:
        if closed.is_set():
            return
        async with send_lock:
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({**msg, "streamSid": stream_sid}))

    async def hangup() -> None:
        closed.set()

    call = PhoneCall(send, hangup, agent, llm, repo, tts, call_label=call_sid[-8:])
    try:
        stt = await stt_factory(dg_key)
    except Exception as exc:  # noqa: BLE001
        log.warning("phone call %s: speech recognition unavailable (%s)", call.label, type(exc).__name__)
        if isinstance(tts, DeepgramTTS):
            await tts.aclose()
        await ws.close(1011)
        return

    async def pump_stt() -> None:
        async for ev in stt.events():
            if ev["type"] == "transcript":
                await call.on_transcript(ev["text"], ev["is_final"], ev["speech_final"])
            elif ev["type"] == "utterance_end":
                await call.on_utterance_end()

    async def pump_twilio() -> None:
        while True:
            msg = json.loads(await ws.receive_text())
            event = msg.get("event")
            if event == "media" and msg["media"].get("track", "inbound") == "inbound":
                await stt.send(base64.b64decode(msg["media"]["payload"]))
            elif event == "mark":
                await call.on_mark(msg["mark"]["name"])
            elif event == "stop":
                return

    log.info("phone call %s connected agent=%s", call.label, agent.id)
    call.start()
    tasks = [asyncio.create_task(pump_stt()), asyncio.create_task(pump_twilio()), asyncio.create_task(closed.wait())]
    try:
        await asyncio.wait(tasks, timeout=MAX_CALL_SECONDS, return_when=asyncio.FIRST_COMPLETED)
        if call.hanging_up:  # let the goodbye's last frames flush before the socket closes
            await asyncio.sleep(0.5)
    finally:
        for task in tasks:
            task.cancel()
        await call.aclose()
        await stt.close()
        if isinstance(tts, DeepgramTTS):
            await tts.aclose()
        with contextlib.suppress(Exception):
            await ws.close()
        log.info("phone call %s closed turns=%s end_reason=%s", call.label, call.state.turns, call.state.end_reason)
