"""Text utilities: streaming sentence splitter, language detection, guardrail filters."""

from __future__ import annotations

import re

_ABBREVIATIONS = {"rs", "mr", "mrs", "ms", "dr", "no", "e.g", "i.e", "vs", "approx", "st", "inr"}
# Sentence end: terminal punctuation (incl. Devanagari danda), optional closing quotes, then whitespace.
_BOUNDARY = re.compile(r"[.!?।]+[\"'”’)\]]*\s+")
_SOFT_LIMIT = 220  # split very long clauses so TTS can start sooner


class SentenceSplitter:
    """Feed streamed text deltas; get back complete sentences as soon as they're available."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        start = 0
        for m in _BOUNDARY.finditer(self._buf):
            candidate = self._buf[start : m.end()]
            words = candidate[: m.start() - start].split()
            last = words[-1].lower().rstrip(".") if words else ""
            if self._buf[m.start()] == "." and last in _ABBREVIATIONS:
                continue
            if candidate.strip():
                out.append(candidate.strip())
            start = m.end()
        self._buf = self._buf[start:]
        if len(self._buf) > _SOFT_LIMIT:
            cut = max(self._buf.rfind(", ", 0, _SOFT_LIMIT), self._buf.rfind(" — ", 0, _SOFT_LIMIT))
            if cut > 40:
                out.append(self._buf[: cut + 1].strip())
                self._buf = self._buf[cut + 1 :].lstrip()
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_lang(text: str, default: str = "en") -> str:
    """Script-based detection: good enough to pick a TTS voice and STT locale (en vs hi)."""
    deva = len(_DEVANAGARI.findall(text))
    latin = len(_LATIN.findall(text))
    if deva == 0 and latin == 0:
        return default
    return "hi" if deva >= latin else "en"


_OPT_OUT_PATTERNS = [
    r"\bstop calling\b",
    r"\bdon'?t (?:ever )?call\b",
    r"\bdo not (?:ever )?call\b",
    r"\bnever call\b",
    r"\bopt(?:[- ])?out\b",
    r"\bunsubscribe\b",
    r"\bremove my (?:number|name|details)\b",
    r"\b(?:call|phone) (?:mat|na) kar",
    r"\bdobara (?:call|phone) mat\b",
    r"(?:कॉल|फोन|फ़ोन) (?:मत|ना|न) कर",
    r"दोबारा (?:कॉल|फोन|फ़ोन) मत",
]
_OPT_OUT = re.compile("|".join(_OPT_OUT_PATTERNS), re.IGNORECASE)


def is_opt_out(text: str) -> bool:
    return bool(_OPT_OUT.search(text))


# 12-19 digits possibly separated by spaces/dashes (card numbers), or short codes after CVV/OTP/PIN.
_CARD_NUMBER = re.compile(r"(?:\d[ -]?){12,19}")
_SECRET_CODE = re.compile(r"\b(cvv|cvc|otp|pin|upi pin|password)\b\D{0,15}(\d[ -]?){3,8}", re.IGNORECASE)


def redact_payment_data(text: str) -> tuple[str, bool]:
    """Returns (redacted_text, was_redacted). Payment secrets never reach the LLM or the transcript."""
    redacted = _CARD_NUMBER.sub("[redacted]", text)
    redacted = _SECRET_CODE.sub(lambda m: f"{m.group(1)} [redacted]", redacted)
    return redacted, redacted != text
