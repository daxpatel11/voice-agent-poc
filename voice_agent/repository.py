"""Data access behind an interface. Today: read-only JSON files. Later: Cosmos/Postgres."""

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol


class Repository(Protocol):
    """Data-access interface the tools use (carts, offers, catalog, delivery estimates). Swap in Cosmos/Postgres later."""
    @cached_property
    def _catalog(self) -> dict[str, Any]:
        return self._load("catalog.json")

    def get_cart(self, customer_id: str) -> dict[str, Any] | None: ...
    def get_offer(self, sku: str) -> dict[str, Any] | None: ...
    def get_delivery_estimate(self, sku: str) -> dict[str, Any]: ...
    def search_catalog(self, query: str, limit: int = 4) -> list[dict[str, Any]]: ...
    def get_product(self, sku: str) -> dict[str, Any] | None: ...


class JsonRepository:
    """Read-only repository over data/*.json. Never writes to disk (serverless-safe)."""

    def __init__(self, data_dir: Path):
        self._dir = Path(data_dir)

    def _load(self, name: str) -> dict[str, Any]:
        with (self._dir / name).open(encoding="utf-8") as f:
            return json.load(f)

    @cached_property
    def _carts(self) -> dict[str, Any]:
        return self._load("carts.json")

    @cached_property
    def _offers(self) -> dict[str, Any]:
        return self._load("offers.json")

    @cached_property
    def _delivery(self) -> dict[str, Any]:
        return self._load("delivery.json")

    @cached_property
    def _catalog(self) -> dict[str, Any]:
        return self._load("catalog.json")

    def get_cart(self, customer_id: str) -> dict[str, Any] | None:
        return self._carts.get(customer_id)

    def get_offer(self, sku: str) -> dict[str, Any] | None:
        return self._offers.get(sku)

    def get_delivery_estimate(self, sku: str) -> dict[str, Any]:
        return self._delivery.get(sku) or self._delivery["default"]

    def get_product(self, sku: str) -> dict[str, Any] | None:
        product = self._catalog.get(sku)
        return dict(product, sku=sku) if product else None

    def search_catalog(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
        q = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
        words = {w.rstrip("s") for w in q.split() if len(w) > 2}
        scored = []
        for sku, p in self._catalog.items():
            haystack = " ".join([p["name"], p["short_name"], *p["keywords"]]).lower()
            score = sum(3 for k in p["keywords"] if k in q) + sum(1 for w in words if w in haystack)
            if score:
                scored.append((score, sku))
        scored.sort(key=lambda x: -x[0])
        return [dict(self._catalog[sku], sku=sku) for _, sku in scored[:limit]]
