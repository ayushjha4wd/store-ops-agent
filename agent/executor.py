"""Apply an approved write, then read back and compare. Never trusts a 200 response."""

from __future__ import annotations

import os
import time

from agent.store_client import StoreClient, StoreError

PRICE_ATTEMPTS = 3
STATUS_POLL_S = float(os.environ.get("AGENT_STATUS_POLL_S", "6"))


def apply_write(client: StoreClient, tool: str, args: dict, log) -> dict:
    """Returns {ok, verified_value, attempts, error}. `log(event, **data)` records trace events."""
    try:
        return _APPLY[tool](client, args, log)
    except StoreError as e:
        log("write_error", tool=tool, status=e.status, detail=e.detail)
        return {"ok": False, "error": f"HTTP {e.status}: {e.detail}", "verified_value": None}


def _price(client: StoreClient, a: dict, log) -> dict:
    want = round(float(a["price"]), 2)
    seen = None
    for attempt in range(1, PRICE_ATTEMPTS + 1):
        client.request("PATCH", f"/products/{a['product_id']}/price",
                       json={"price": want, "reason": a["reason"]})
        seen = client.get(f"/products/{a['product_id']}")["price"]
        log("readback", tool="update_price", attempt=attempt, requested=want, observed=seen)
        if abs(seen - want) < 0.005:
            return {"ok": True, "verified_value": seen, "attempts": attempt}
    return {"ok": False, "verified_value": seen, "attempts": PRICE_ATTEMPTS,
            "error": f"silent write failure: requested {want:.2f}, store still shows {seen:.2f}"}


def _status(client: StoreClient, a: dict, log) -> dict:
    client.request("PATCH", f"/products/{a['product_id']}/status",
                   json={"status": a["status"], "reason": a["reason"]})
    deadline, polls, seen = time.monotonic() + STATUS_POLL_S, 0, None
    while True:
        polls += 1
        seen = client.get(f"/products/{a['product_id']}")["status"]
        log("readback", tool="update_status", poll=polls, requested=a["status"], observed=seen)
        if seen == a["status"]:
            return {"ok": True, "verified_value": seen, "attempts": polls}
        if time.monotonic() > deadline:
            return {"ok": False, "verified_value": seen,
                    "error": f"status still {seen!r} after {STATUS_POLL_S}s of polling"}
        time.sleep(0.5)


def _restock(client: StoreClient, a: dict, log) -> dict:
    order = client.request("POST", "/restock-orders",
                           json={"product_id": a["product_id"], "quantity": a["quantity"],
                                 "reason": a["reason"]})
    found = [o for o in client.get("/restock-orders", product_id=a["product_id"])
             if o["id"] == order["id"]]
    log("readback", tool="create_restock_order", order_id=order["id"], found=bool(found))
    if found and found[0]["quantity"] == a["quantity"] and found[0]["status"] == "open":
        return {"ok": True, "verified_value": {"order_id": order["id"], "quantity": a["quantity"],
                                               "total_cost": found[0]["total_cost"]}}
    return {"ok": False, "verified_value": None, "error": f"order {order['id']} not found on read-back"}


_APPLY = {"update_price": _price, "update_status": _status, "create_restock_order": _restock}
