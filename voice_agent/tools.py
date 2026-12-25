"""Tools the agent can call. All operate on fake data; writes only touch the call state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from .repository import Repository
from .state import CallState


@dataclass
class ToolContext:
    """What a tool may touch while it runs: the read-only data repository and the mutable call state."""
    repo: Repository
    state: CallState


@dataclass(frozen=True)
class Tool:
    """One callable tool: name, description and JSON schema (shown to the LLM) plus the Python function that runs it."""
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


def _money(x: float) -> float:
    return round(float(x) + 1e-9, 2)


def _ensure_cart(ctx: ToolContext) -> list[dict[str, Any]]:
    if ctx.state.cart is None:
        seed = ctx.repo.get_cart(ctx.state.customer_id) or {}
        ctx.state.cart = [
            {k: i.get(k) for k in ("sku", "variant", "name", "short_name", "unit_price", "quantity")}
            for i in seed.get("items", [])
        ]
    return ctx.state.cart


def cart_summary(state: CallState) -> dict[str, Any] | None:
    """Cart lines, savings and total, computed from call state only (also used in the prompt)."""
    if state.cart is None:
        return None
    cart = state.cart
    offer = state.facts.get("offer") or {}
    subtotal = _money(sum(i["unit_price"] * i["quantity"] for i in cart))
    savings = _money(
        sum(offer.get("instant_savings", 0) for i in cart if offer.get("found") and offer.get("sku") == i["sku"])
    )
    return {
        "found": bool(cart),
        "items": cart,
        "item_count": sum(i["quantity"] for i in cart),
        "subtotal": subtotal,
        "savings": savings,
        "total": _money(subtotal - savings),
        "currency": "USD",
    }


def cart_view(ctx: ToolContext) -> dict[str, Any]:
    _ensure_cart(ctx)
    seed = ctx.repo.get_cart(ctx.state.customer_id) or {}
    return {"first_name": seed.get("first_name"), **cart_summary(ctx.state)}


def get_cart(ctx: ToolContext, _args: dict[str, Any]) -> dict[str, Any]:
    view = cart_view(ctx)
    if not view["found"]:
        view["message"] = "Cart is empty."
    return view


def get_offer(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    sku = args.get("sku") or _first_sku(ctx)
    if not sku:
        return {"found": False, "message": "No item in cart; call get_cart first."}
    offer = ctx.repo.get_offer(sku)
    if not offer:
        return {"found": False, "sku": sku, "message": "No active offer for this item."}
    line = _cart_line(ctx, sku)
    result = dict(offer, found=True)
    if line:
        result["original_price"] = line["unit_price"]
        result["offer_price"] = _money(line["unit_price"] - offer.get("instant_savings", 0))
        result["currency"] = "USD"
    ctx.state.facts["offer"] = result
    return result


def _product_view(p: dict[str, Any]) -> dict[str, Any]:
    return {"sku": p["sku"], "name": p["short_name"], "variants": p["variants"]}


def search_products(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()[:80]
    results = [_product_view(p) for p in ctx.repo.search_catalog(query)] if query else []
    if not results:
        return {"found": False, "query": query, "results": [], "message": "Nothing matched. Ask what else they'd like."}
    return {"found": True, "query": query, "results": results}


def _resolve_variant(product: dict[str, Any], wanted: Any) -> dict[str, Any] | None:
    variants = product["variants"]
    if not wanted:
        return variants[0] if len(variants) == 1 else None
    w = str(wanted).lower().strip()
    return next((v for v in variants if w in (v["id"].lower(), v["label"].lower())), None) or next(
        (v for v in variants if w in v["label"].lower() or v["id"].lower() in w), None
    )


def _quantity(args: dict[str, Any], default: int = 1) -> int | None:
    try:
        q = int(args.get("quantity") or default)
    except (TypeError, ValueError):
        return None
    return q if 1 <= q <= 20 else None


def add_item_to_cart(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    product = ctx.repo.get_product(str(args.get("sku") or ""))
    if not product:
        return {"ok": False, "message": "Unknown sku. Use search_products first."}
    variant = _resolve_variant(product, args.get("variant"))
    if not variant:
        options = [v["label"] for v in product["variants"]]
        return {"ok": False, "message": f"Ask which option they want: {', '.join(options)}.", "options": options}
    qty = _quantity(args)
    if qty is None:
        return {"ok": False, "message": "quantity must be between 1 and 20."}
    cart = _ensure_cart(ctx)
    line = next((i for i in cart if i["sku"] == product["sku"] and i["variant"] == variant["id"]), None)
    if line:
        line["quantity"] = min(line["quantity"] + qty, 20)
    else:
        line = {
            "sku": product["sku"],
            "variant": variant["id"],
            "name": f'{product["short_name"]} ({variant["label"]})',
            "short_name": product["short_name"],
            "unit_price": variant["price"],
            "quantity": qty,
        }
        cart.append(line)
    return {"ok": True, "added": line, "cart": cart_view(ctx)}


def modify_cart(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    cart = _ensure_cart(ctx)
    sku = str(args.get("sku") or "")
    matches = [i for i in cart if i["sku"] == sku] or ([cart[-1]] if not sku and cart else [])
    if not matches:
        return {"ok": False, "message": "That item is not in the cart.", "cart": cart_view(ctx)}
    line = matches[-1]
    action = args.get("action")
    if action == "remove":
        cart.remove(line)
        return {"ok": True, "removed": line, "cart": cart_view(ctx)}
    if action != "update":
        return {"ok": False, "message": "action must be 'update' or 'remove'."}
    if args.get("variant"):
        product = ctx.repo.get_product(line["sku"])
        variant = _resolve_variant(product, args["variant"]) if product else None
        if not variant:
            options = [v["label"] for v in product["variants"]] if product else []
            return {"ok": False, "message": f"Unknown option. Available: {', '.join(options) or 'none'}.", "options": options}
        line.update(variant=variant["id"], name=f'{product["short_name"]} ({variant["label"]})', unit_price=variant["price"])
    if args.get("quantity") is not None:
        qty = _quantity(args)
        if qty is None:
            return {"ok": False, "message": "quantity must be between 1 and 20."}
        line["quantity"] = qty
    return {"ok": True, "updated": line, "cart": cart_view(ctx)}


def get_recommendations(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    sku = args.get("sku") or (_ensure_cart(ctx)[-1]["sku"] if _ensure_cart(ctx) else None)
    product = ctx.repo.get_product(sku) if sku else None
    in_cart = {i["sku"] for i in _ensure_cart(ctx)}
    recs = [ctx.repo.get_product(s) for s in (product or {}).get("frequently_bought_with", []) if s not in in_cart]
    recs = [_product_view(p) for p in recs if p]
    return {"found": bool(recs), "for_sku": sku, "results": recs}


def place_order(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    view = cart_view(ctx)
    if not view["found"]:
        return {"ok": False, "message": "Cart is empty."}
    mode = args.get("payment_mode") or "pay_in_full"
    fulfillment = args.get("fulfillment") or "delivery"
    if mode not in ("pay_in_full", "monthly"):
        return {"ok": False, "message": "payment_mode must be 'pay_in_full' or 'monthly'."}
    if fulfillment not in ("pickup", "delivery"):
        return {"ok": False, "message": "fulfillment must be 'pickup' or 'delivery'."}
    signature = hashlib.sha1(json.dumps(view["items"], sort_keys=True).encode()).hexdigest()
    for existing in ctx.state.orders:  # idempotent per call + cart contents
        if existing.get("cart_signature") == signature:
            return dict(existing, ok=True, duplicate=True)
    order_id = "SC-" + hashlib.sha1(f"{ctx.state.call_id}:{signature}".encode()).hexdigest()[:8].upper()
    eta = ctx.repo.get_delivery_estimate("pickup" if fulfillment == "pickup" else view["items"][0]["sku"])
    order = {
        "order_id": order_id,
        "items": [f'{i["quantity"]} x {i["name"]}' for i in view["items"]],
        "total": view["total"],
        "savings": view["savings"],
        "payment_mode": mode,
        "monthly_months": args.get("monthly_months") if mode == "monthly" else None,
        "fulfillment": fulfillment,
        "delivery_estimate": eta["estimate_text"],
        "cart_signature": signature,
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
    cart = _ensure_cart(ctx)
    return cart[0]["sku"] if cart else None


def _cart_line(ctx: ToolContext, sku: str) -> dict[str, Any] | None:
    return next((i for i in _ensure_cart(ctx) if i["sku"] == sku), None)


_SKU_PARAM = {"type": "string", "description": "Item SKU from get_cart. Optional; defaults to the first cart item."}
_STR = {"type": "string"}

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("get_cart", "Get the customer's current cart: items, savings and total.", _no_params(), get_cart),
        Tool(
            "get_offer",
            "Get the current limited-time offer for a cart item (instant savings, free shipping, monthly payments).",
            {"type": "object", "properties": {"sku": _SKU_PARAM}, "additionalProperties": False},
            get_offer,
        ),
        Tool(
            "search_products",
            "Search the Sam's Club catalog (cafe, deli, grocery, household). Returns products with their options and prices.",
            {"type": "object", "properties": {"query": {"type": "string", "description": "e.g. 'pizza', 'water'"}}, "required": ["query"], "additionalProperties": False},
            search_products,
        ),
        Tool(
            "add_item_to_cart",
            "Add a product to the cart once the customer has chosen it and its option (size/pack).",
            {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "sku from search_products"},
                    "variant": {"type": "string", "description": "option id or label, e.g. 'whole', 'slice', '40-pack'"},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
            add_item_to_cart,
        ),
        Tool(
            "modify_cart",
            "Change or remove an item already in the cart (customer changed their mind).",
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["update", "remove"]},
                    "sku": {"type": "string", "description": "sku of the cart line; defaults to the last item added"},
                    "variant": {"type": "string", "description": "new option, for update"},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            modify_cart,
        ),
        Tool(
            "get_recommendations",
            "Get items frequently bought with a product, for a short, natural upsell.",
            {"type": "object", "properties": {"sku": _STR}, "additionalProperties": False},
            get_recommendations,
        ),
        Tool(
            "place_order",
            "Place the order for the whole cart (demo: no real order). Returns order id, total and pickup/delivery estimate.",
            {
                "type": "object",
                "properties": {
                    "payment_mode": {"type": "string", "enum": ["pay_in_full", "monthly"]},
                    "monthly_months": {"type": "integer", "description": "Number of monthly payments, if monthly."},
                    "fulfillment": {"type": "string", "enum": ["pickup", "delivery"]},
                },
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
            "End the call, in the same reply as your goodbye. Only after asking if there's anything else and hearing no (skip that question on opt-out, when they're busy or need to go, or when they already said goodbye). Reasons: completed, not_now, self_serve (they'll do it themselves), declined, opt_out, handoff.",
            {
                "type": "object",
                "properties": {"reason": {"type": "string", "enum": ["completed", "not_now", "self_serve", "declined", "opt_out", "handoff"]}},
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
