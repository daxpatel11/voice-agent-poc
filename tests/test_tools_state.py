import pytest

from voice_agent.agents import load_agents
from voice_agent.config import ROOT_DIR
from voice_agent.state import CallState, InvalidStateToken, sign_state, verify_state
from voice_agent.tools import ToolContext, get_cart, get_offer, place_order, tools_for


@pytest.fixture
def ctx(repo):
    return ToolContext(repo=repo, state=CallState(agent_id="cart-recovery", customer_id="cust_001"))


def test_get_cart_caches_fact_in_state(ctx):
    result = get_cart(ctx, {})
    assert result["items"][0]["short_name"] == "iPad mini"
    assert ctx.state.facts["cart"] == result


def test_get_offer_computes_offer_price(ctx):
    offer = get_offer(ctx, {})
    assert offer["discount_pct"] == 10 and offer["no_cost_emi"] is True
    assert offer["original_price"] == 49900 and offer["offer_price"] == 44910


def test_place_order_is_fake_idempotent_and_validated(ctx):
    assert place_order(ctx, {"payment_mode": "card"})["ok"] is False
    first = place_order(ctx, {"payment_mode": "emi", "emi_months": 6})
    again = place_order(ctx, {"payment_mode": "emi"})
    assert first["ok"] and first["delivery_estimate"] == "within two working days"
    assert again["order_id"] == first["order_id"] and again["duplicate"]
    assert len(ctx.state.orders) == 1


def test_other_customer_cart_is_not_reachable_via_args(ctx):
    assert get_cart(ctx, {"customer_id": "cust_002"})["items"][0]["sku"] == "SKU-IPAD-MINI-128"


def test_agent_yaml_only_references_known_tools():
    for agent in load_agents(ROOT_DIR / "voice_agent" / "agents").values():
        assert {"end_call", "handoff_to_human"} <= tools_for(agent.tools).keys()
    with pytest.raises(ValueError):
        tools_for(["delete_everything"])


def test_state_token_roundtrip_and_tamper_detection():
    state = CallState(agent_id="cart-recovery", customer_id="cust_001", language="hi")
    token = sign_state(state, "s3cret")
    assert verify_state(token, "s3cret") == state
    with pytest.raises(InvalidStateToken):
        verify_state(token, "other-secret")
    body, sig = token.split(".")
    with pytest.raises(InvalidStateToken):
        verify_state(body[:-2] + "xx." + sig, "s3cret")
