"""Tools the agent can call. All operate on fake data; writes only touch the call state."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable

from .repository import Repository
from .state import CallState


@dataclass
class ToolContext:
    repo: Repository
    state: CallState


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[ToolContext, dict[str, Any]], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def _no_params() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "additionalProperties": False}


def _price_after_discount(price: int, pct: int) -> int:
    return round(price * (100 - pct) / 100)


def get_cart(ctx: ToolContext, _args: dict[str, Any]) -> dict[str, Any]:
    cart = ctx.repo.get_cart(ctx.state.customer_id)
    if not cart or not cart.get("items"):
        return {"found": False, "message": "Cart is empty."}
    result = {"found": True, "first_name": cart.get("first_name"), "items": cart["items"]}
    ctx.state.facts["cart"] = result
    return result


def get_offer(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    sku = args.get("sku") or _first_sku(ctx)
    if not sku:
        return {"found": False, "message": "No item in cart; call get_cart first."}
    offer = ctx.repo.get_offer(sku)
    if not offer:
        return {"found": False, "sku": sku, "message": "No active offer for this item."}
    item = _cart_item(ctx, sku)
    result = dict(offer, found=True)
    if item:
        result["original_price"] = item["unit_price"]
        result["offer_price"] = _price_after_discount(item["unit_price"], offer["discount_pct"])
        result["currency"] = item.get("currency", "INR")
    ctx.state.facts["offer"] = result
    return result


def place_order(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    sku = args.get("sku") or _first_sku(ctx)
    mode = args.get("payment_mode")
    if not sku or not _cart_item(ctx, sku):
        return {"ok": False, "message": "Item not found in cart."}
    if mode not in ("one_time", "emi"):
        return {"ok": False, "message": "payment_mode must be 'one_time' or 'emi'."}
    for existing in ctx.state.orders:  # idempotent per call + sku
        if existing["sku"] == sku:
            return dict(existing, ok=True, duplicate=True)
    order_id = "NM-" + hashlib.sha1(f"{ctx.state.call_id}:{sku}".encode()).hexdigest()[:8].upper()
    delivery = ctx.repo.get_delivery_estimate(sku)
    order = {
        "order_id": order_id,
        "sku": sku,
        "payment_mode": mode,
        "emi_months": args.get("emi_months") if mode == "emi" else None,
        "delivery_estimate": delivery["estimate_text"],
        "status": "confirmed (demo - no real order placed)",
    }
    ctx.state.orders.append(order)
    return dict(order, ok=True)


def end_call(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    ctx.state.ended = True
    ctx.state.end_reason = args.get("reason") or "completed"
    if ctx.state.end_reason == "opt_out":
        ctx.state.opted_out = True
    return {"ok": True, "note": "Say a short goodbye if you haven't already. Do not ask further questions."}


def handoff_to_human(ctx: ToolContext, _args: dict[str, Any]) -> dict[str, Any]:
    ctx.state.handoff = True
    return {"ok": True, "note": "Tell the customer a human colleague will call them back shortly."}


def _first_sku(ctx: ToolContext) -> str | None:
    cart = ctx.state.facts.get("cart") or get_cart(ctx, {})
    items = cart.get("items") or []
    return items[0]["sku"] if items else None


def _cart_item(ctx: ToolContext, sku: str) -> dict[str, Any] | None:
    cart = ctx.repo.get_cart(ctx.state.customer_id) or {}
    return next((i for i in cart.get("items", []) if i["sku"] == sku), None)


_SKU_PARAM = {"type": "string", "description": "Item SKU from get_cart. Optional; defaults to the first cart item."}

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("get_cart", "Get the items the customer left in their cart.", _no_params(), get_cart),
        Tool(
            "get_offer",
            "Get the current limited-time offer for a cart item (discount, No Cost EMI, prices).",
            {"type": "object", "properties": {"sku": _SKU_PARAM}, "additionalProperties": False},
            get_offer,
        ),
        Tool(
            "place_order",
            "Record the order after the customer has completed payment in the app. Returns order id and delivery estimate.",
            {
                "type": "object",
                "properties": {
                    "sku": _SKU_PARAM,
                    "payment_mode": {"type": "string", "enum": ["one_time", "emi"]},
                    "emi_months": {"type": "integer", "description": "EMI tenure in months, if EMI."},
                },
                "required": ["payment_mode"],
                "additionalProperties": False,
            },
            place_order,
        ),
    ]
}

# Always available to every agent (call control, not business data).
CONTROL_TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "end_call",
            "End the call. Use after closing, on 'not now', or immediately on opt-out.",
            {
                "type": "object",
                "properties": {"reason": {"type": "string", "enum": ["completed", "not_now", "declined", "opt_out", "handoff"]}},
                "required": ["reason"],
                "additionalProperties": False,
            },
            end_call,
        ),
        Tool("handoff_to_human", "Transfer the customer to a human agent (they will get a call back).", _no_params(), handoff_to_human),
    ]
}


def tools_for(allowed: list[str]) -> dict[str, Tool]:
    unknown = set(allowed) - TOOLS.keys()
    if unknown:
        raise ValueError(f"Unknown tools in agent config: {sorted(unknown)}")
    return {name: TOOLS[name] for name in allowed} | CONTROL_TOOLS
