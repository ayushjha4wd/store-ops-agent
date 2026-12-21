"""Deterministic policy hook. Every tool call passes through `decide` at dispatch.

allow -> read / analysis tools
ask   -> any write tool that passes the rules below (needs human approval)
block -> write tools violating a rule, regardless of what the model or reviewer asks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MAX_PRICE_CHANGE_PCT = 0.30
MAX_RESTOCK_TOTAL = 5000.00
MIN_STOCK_FOR_DISCOUNT = 1

Decision = Literal["allow", "ask", "block"]


@dataclass
class PolicyResult:
    decision: Decision
    reasons: list[str]


def decide(tool_name: str, kind: str, args: dict, product: dict | None) -> PolicyResult:
    if kind == "read":
        return PolicyResult("allow", [])
    if product is None:
        return PolicyResult("block", [f"unknown product {args.get('product_id')!r}"])
    reasons = _RULES[tool_name](args, product)
    return PolicyResult("block" if reasons else "ask", reasons)


def _price_rules(args: dict, p: dict) -> list[str]:
    new, cur, cost = float(args["price"]), float(p["price"]), float(p["unit_cost"])
    out = []
    if new < cost:
        out.append(f"price {new:.2f} is below unit_cost {cost:.2f}")
    change = abs(new - cur) / cur
    if change > MAX_PRICE_CHANGE_PCT:
        out.append(f"price change {change:.1%} exceeds {MAX_PRICE_CHANGE_PCT:.0%} single-step limit")
    if new < cur and p["stock"] < MIN_STOCK_FOR_DISCOUNT:
        out.append(f"cannot discount {p['id']}: out of stock (stock={p['stock']})")
    return out


def _status_rules(args: dict, p: dict) -> list[str]:
    return []  # visibility changes are always reviewable, never auto-blocked


def _restock_rules(args: dict, p: dict) -> list[str]:
    qty = int(args["quantity"])
    total = qty * float(p["unit_cost"])
    out = []
    if qty <= 0:
        out.append("quantity must be positive")
    if total > MAX_RESTOCK_TOTAL:
        out.append(f"restock total ${total:,.2f} exceeds ${MAX_RESTOCK_TOTAL:,.0f} limit")
    if qty > p["supplier_max_restock"]:
        out.append(f"quantity {qty} exceeds supplier max {p['supplier_max_restock']}")
    return out


_RULES = {
    "update_price": _price_rules,
    "update_status": _status_rules,
    "create_restock_order": _restock_rules,
}
