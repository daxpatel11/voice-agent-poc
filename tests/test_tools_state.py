import pytest

from voice_agent.agents import load_agents
from voice_agent.config import ROOT_DIR
from voice_agent.state import CallState, InvalidStateToken, sign_state, verify_state
from voice_agent.tools import (
    ToolContext,
    add_item_to_cart,
    get_cart,
    get_offer,
    get_recommendations,
    modify_cart,
    place_order,
    search_products,
    tools_for,
)


@pytest.fixture
def ctx(repo):
    return ToolContext(repo=repo, state=CallState(agent_id="cart-recovery", customer_id="cust_001"))


@pytest.fixture
def order_ctx(repo):
    return ToolContext(repo=repo, state=CallState(agent_id="order-assistant", customer_id="cust_100"))


def test_get_cart_seeds_working_cart_in_state(ctx):
    result = get_cart(ctx, {})
    assert result["items"][0]["short_name"] == "Samsung 65-inch TV"
    assert result["total"] == 449.98 and ctx.state.cart == result["items"]


def test_get_offer_applies_instant_savings_to_cart_total(ctx):
    offer = get_offer(ctx, {})
    assert offer["instant_savings"] == 50 and offer["free_shipping"] is True
    assert offer["original_price"] == 449.98 and offer["offer_price"] == 399.98
    assert get_cart(ctx, {})["total"] == 399.98


def test_place_order_is_fake_idempotent_and_validated(ctx):
    assert place_order(ctx, {"payment_mode": "card"})["ok"] is False
    first = place_order(ctx, {"payment_mode": "monthly", "monthly_months": 12})
    again = place_order(ctx, {"payment_mode": "monthly"})
    assert first["ok"] and first["delivery_estimate"] == "within two business days"
    assert first["order_id"].startswith("SC-") and first["monthly_months"] == 12
    assert again["order_id"] == first["order_id"] and again["duplicate"]
    assert len(ctx.state.orders) == 1


def test_other_customer_cart_is_not_reachable_via_args(ctx):
    assert get_cart(ctx, {"customer_id": "cust_002"})["items"][0]["sku"] == "SC-TV-SAMSUNG-65"


def test_search_add_modify_remove_and_order(order_ctx):
    assert get_cart(order_ctx, {})["found"] is False
    names = [r["name"] for r in search_products(order_ctx, {"query": "pizza"})["results"]]
    assert set(names) == {"cheese pizza", "pepperoni pizza", "combo pizza"}
    assert search_products(order_ctx, {"query": "spaceship"})["found"] is False

    ask = add_item_to_cart(order_ctx, {"sku": "SC-CAFE-PIZZA-PEPPERONI"})
    assert ask["ok"] is False and ask["options"] == ["whole 16-inch pizza", "slice"]  # must ask which option
    added = add_item_to_cart(order_ctx, {"sku": "SC-CAFE-PIZZA-PEPPERONI", "variant": "slice"})
    assert added["ok"] and added["cart"]["total"] == 1.98
    assert add_item_to_cart(order_ctx, {"sku": "SC-CAFE-PIZZA-PEPPERONI", "variant": "slice"})["added"]["quantity"] == 2

    updated = modify_cart(order_ctx, {"action": "update", "variant": "whole", "quantity": 1})  # defaults to last line
    assert updated["ok"] and updated["cart"]["total"] == 9.98
    assert modify_cart(order_ctx, {"action": "update", "variant": "gigantic"})["ok"] is False
    add_item_to_cart(order_ctx, {"sku": "SC-CAFE-DRINK", "variant": "Large", "quantity": 2})
    assert get_cart(order_ctx, {})["total"] == 11.98
    assert modify_cart(order_ctx, {"action": "remove", "sku": "SC-CAFE-DRINK"})["cart"]["item_count"] == 1
    assert modify_cart(order_ctx, {"action": "remove", "sku": "nope"})["ok"] is False

    order = place_order(order_ctx, {"fulfillment": "pickup"})
    assert order["ok"] and order["total"] == 9.98 and "pickup" in order["delivery_estimate"]
    assert order["payment_mode"] == "pay_in_full"


def test_add_item_rejects_unknown_sku_and_bad_quantity(order_ctx):
    assert add_item_to_cart(order_ctx, {"sku": "SC-FAKE"})["ok"] is False
    assert add_item_to_cart(order_ctx, {"sku": "SC-CAFE-CHURRO", "quantity": 500})["ok"] is False
    assert not order_ctx.state.cart


def test_recommendations_skip_items_already_in_cart(order_ctx):
    add_item_to_cart(order_ctx, {"sku": "SC-CAFE-PIZZA-CHEESE", "variant": "whole"})
    add_item_to_cart(order_ctx, {"sku": "SC-CAFE-DRINK", "variant": "regular"})
    recs = get_recommendations(order_ctx, {"sku": "SC-CAFE-PIZZA-CHEESE"})
    assert [r["name"] for r in recs["results"]] == ["churro"]


def test_cart_survives_signed_state_roundtrip(order_ctx):
    add_item_to_cart(order_ctx, {"sku": "MM-WATER", "variant": "40-pack"})
    restored = verify_state(sign_state(order_ctx.state, "k"), "k")
    assert restored.cart == order_ctx.state.cart and restored.cart[0]["variant"] == "40pk"


def test_agent_yaml_only_references_known_tools():
    for agent in load_agents(ROOT_DIR / "voice_agent" / "agents").values():
        assert {"end_call", "handoff_to_human"} <= tools_for(agent.tools).keys()
    with pytest.raises(ValueError):
        tools_for(["delete_everything"])


def test_state_token_roundtrip_and_tamper_detection():
    state = CallState(agent_id="cart-recovery", customer_id="cust_001", cart=[])
    token = sign_state(state, "s3cret")
    assert verify_state(token, "s3cret") == state
    with pytest.raises(InvalidStateToken):
        verify_state(token, "other-secret")
    body, sig = token.split(".")
    with pytest.raises(InvalidStateToken):
        verify_state(body[:-2] + "xx." + sig, "s3cret")
