import pytest

from voice_agent.text import SentenceSplitter, detect_lang, is_opt_out, redact_payment_data


def stream(chunks):
    s = SentenceSplitter()
    out = []
    for c in chunks:
        out += s.feed(c)
    return out + s.flush()


def test_splitter_emits_sentences_as_they_complete():
    s = SentenceSplitter()
    assert s.feed("Great! So, I noticed you left") == ["Great!"]
    assert s.feed(" an iPad mini in your cart. Would") == ["So, I noticed you left an iPad mini in your cart."]
    assert s.feed(" you like a deal?") == []
    assert s.flush() == ["Would you like a deal?"]


def test_splitter_keeps_decimals_abbreviations_and_handles_danda():
    assert stream(["It costs Rs. 44,910.50 now. ", "Okay?"]) == ["It costs Rs. 44,910.50 now.", "Okay?"]
    assert stream(["नमस्ते! मैं सिमरन हूँ। ", "क्या आपके पास समय है?"]) == ["नमस्ते!", "मैं सिमरन हूँ।", "क्या आपके पास समय है?"]


def test_splitter_breaks_very_long_clauses_for_tts_latency():
    long = "word " * 30 + ", and then " + "more " * 30
    parts = stream([long])
    assert len(parts) == 2 and parts[0].endswith(",")


@pytest.mark.parametrize("text,lang", [("Hello there", "en"), ("नमस्ते, आप कैसे हैं", "hi"), ("123", "en"), ("आपका EMI तैयार है", "hi")])
def test_detect_lang(text, lang):
    assert detect_lang(text) == lang


@pytest.mark.parametrize(
    "text",
    ["Please stop calling me", "Don't call me again", "I want to opt out", "unsubscribe", "mujhe call mat karo", "मुझे कॉल मत करो"],
)
def test_opt_out_detected(text):
    assert is_opt_out(text)


@pytest.mark.parametrize("text", ["No thanks", "not now", "stop, wait", "I'll call you later", "done"])
def test_opt_out_not_triggered_by_normal_replies(text):
    assert not is_opt_out(text)


def test_redacts_card_numbers_and_codes():
    text, hit = redact_payment_data("my card is 4111 1111 1111 1111 and cvv is 123")
    assert hit and "4111" not in text and "123" not in text
    assert redact_payment_data("I want 6 months EMI") == ("I want 6 months EMI", False)
