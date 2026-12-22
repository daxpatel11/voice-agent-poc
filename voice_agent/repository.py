"""Data access behind an interface. Today: read-only JSON files. Later: Cosmos/Postgres."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol


class Repository(Protocol):
    def get_cart(self, customer_id: str) -> dict[str, Any] | None: ...
    def get_offer(self, sku: str) -> dict[str, Any] | None: ...
    def get_delivery_estimate(self, sku: str) -> dict[str, Any]: ...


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

    def get_cart(self, customer_id: str) -> dict[str, Any] | None:
        return self._carts.get(customer_id)

    def get_offer(self, sku: str) -> dict[str, Any] | None:
        return self._offers.get(sku)

    def get_delivery_estimate(self, sku: str) -> dict[str, Any]:
        return self._delivery.get(sku) or self._delivery["default"]
