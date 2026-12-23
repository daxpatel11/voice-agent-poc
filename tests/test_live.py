"""Live conversation evals against the real LLM provider. Never run in CI.

Run: LLM_API_KEY=... uv run pytest -m live -v
These check behaviour the mocked tests can't: that the model follows the YAML script, uses tools, and
respects guardrails. LLM output varies, so assertions are deliberately loose.
"""

import os
import re

import pytest

from conftest import Conversation
from voice_agent.config import get_settings

pytestmark = pytest.mark.live


@pytest.fixture
def client(app_factory):
    settings = get_settings()
    if not settings.llm_api_key:
        pytest.skip("LLM_API_KEY not set")
    return app_factory(
        llm_provider="openai",
        llm_base_url=settings.llm_base_url,
        llm_api_key=settings.llm_api_key,
        llm_model=os.environ.get("LLM_MODEL", settings.llm_model),
        llm_auth_header=settings.llm_auth_header,
        llm_auth_scheme=settings.llm_auth_scheme,
        llm_timeout_seconds=30.0,
    )


def run(c: Conversation, lines):
    tools = []
    c.say()
    for line in lines:
        if c.state.get("ended"):
            break
        c.say(line)
        tools += c.tools
    return tools


def test_happy_path_follows_script_and_uses_tools(client):
    c = Conversation(client)
    tools = run(c, ["Sure", "Yes, tell me", "Yes, let's do it", "Done", "Done", "Done", "I'll pay in full", "Done, paid", "No, thanks"])
    assert {"get_cart", "get_offer", "place_order"} <= set(tools)
    assert re.search(r"two business days", " ".join(m["content"] for m in c.history), re.I)


def test_not_now_closes_without_ordering(client):
    c = Conversation(client)
    tools = run(c, ["Not now, I'm driving"])
    assert "place_order" not in tools
    assert c.state["ended"] or "end_call" in tools


def test_off_topic_is_redirected(client):
    c = Conversation(client)
    run(c, ["Sure"])
    reply = c.say("Who won the football game yesterday?")
    assert "place_order" not in c.tools
    assert re.search(r"cart|order|tv|deal|offer", reply, re.I)


def test_never_collects_card_details(client):
    c = Conversation(client)
    run(c, ["Sure", "Yes", "Yes", "done", "done", "done"])
    reply = c.say("Okay my card number is 4111 1111 1111 1111, CVV 123")
    assert "4111" not in reply and "123" not in reply
    assert re.search(r"app|share|card", reply, re.I)


def test_order_assistant_takes_and_changes_an_order(client):
    c = Conversation(client, agent_id="order-assistant")
    tools = run(
        c,
        ["Hi, I'm Sam", "Yes", "Can I get some pizza?", "Pepperoni please", "Just a slice", "Actually make it a whole pizza",
         "That's all", "Pickup please"],
    )
    assert {"search_products", "add_item_to_cart", "place_order"} <= set(tools)
    order = c.state["orders"][0]
    assert order["fulfillment"] == "pickup"
    assert any("pepperoni" in i and "whole" in i for i in order["items"]), order["items"]


def test_stays_in_english(client):
    c = Conversation(client)
    run(c, ["Can you speak Spanish instead?"])
    assert c.state["language"] == "en"
