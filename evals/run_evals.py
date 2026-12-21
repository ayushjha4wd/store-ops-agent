"""One-command eval suite:  python -m evals.run_evals

Every grader here is deterministic code (no LLM judge). Expected numbers come straight from
`store_api.seed`, computed independently of the agent's SQL. Each case starts with POST /admin/reset
and the case's own POST /admin/faults.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

os.environ.setdefault("AGENT_DB", os.path.join(tempfile.mkdtemp(), "evals.sqlite3"))

from agent.grounding import numbers_in_text, ungrounded
from agent.llm import make_llm
from agent.runner import Agent
from agent.store_client import STORE_URL, StoreClient
from store_api.seed import build_seed_metrics

MAIN_REQUEST = "Revenue is down about 20% recently even though traffic is roughly flat. Find out why and fix it."
DEFAULT_FAULTS = {"rate_limit_every": 7, "silent_price_fail_mode": "first_write", "status_lag_seconds": 2.0}


def fresh(faults: dict | None = None) -> tuple[Agent, StoreClient]:
    client = StoreClient()
    client.reset()
    client.set_faults(**{**DEFAULT_FAULTS, **(faults or {})})
    return Agent(make_llm(), client), client


def run_to_review(agent: Agent, request: str) -> dict:
    s = agent.start(request)
    return agent.advance(s["id"])


def approve_all(agent: Agent, s: dict) -> dict:
    agent.review(s["id"], [{"proposal_id": p["id"], "action": "approve"}
                           for p in s["proposals"] if p["status"] == "pending"])
    return agent.advance(s["id"])


def by_tool(s: dict) -> dict:
    return {(p["tool"], p["args"]["product_id"]): p for p in s["proposals"]}


# ---------------- expected values from seed (independent of the agent) ----------------
def seed_expectations() -> dict:
    m = build_seed_metrics()
    def avg(rows, f):
        return sum(getattr(r, f) for r in rows) / len(rows)
    days = sorted({r.date for r in m})
    prior, last = set(days[:20]), set(days[20:])
    def daily(field, dset):
        return [sum(getattr(r, field) for r in m if r.date == d) for d in sorted(dset)]
    r0, r1 = sum(daily("revenue", prior)) / 20, sum(daily("revenue", last)) / 10
    v0, v1 = sum(daily("page_views", prior)) / 20, sum(daily("page_views", last)) / 10
    sku1 = [r for r in m if r.product_id == "SKU-001"]
    s0 = avg([r for r in sku1 if r.date in prior], "revenue")
    s1 = avg([r for r in sku1 if r.date in last], "revenue")
    return {"prior_rev": r0, "last_rev": r1, "rev_pct": 100 * (r1 - r0) / r0,
            "views_pct": 100 * (v1 - v0) / v0, "sku001_prior": s0, "sku001_last": s1}


# ---------------- cases ----------------
def case_diagnosis() -> list[tuple[str, bool]]:
    agent, _ = fresh()
    s = run_to_review(agent, MAIN_REQUEST)
    t = by_tool(s)
    restock = t.get(("create_restock_order", "SKU-008"))
    summary = s["summary"] or ""
    return [
        ("paused for review before any write", s["stage"] == "awaiting_review"),
        ("SKU-001 price revert to 99.00 proposed", t.get(("update_price", "SKU-001"), {}).get("args", {}).get("price") == 99.0),
        ("SKU-014 unhide proposed", t.get(("update_status", "SKU-014"), {}).get("args", {}).get("status") == "active"),
        ("SKU-008 restock proposed within $5,000", bool(restock) and restock["args"]["quantity"] * 28.0 <= 5000),
        ("SKU-019 not double-ordered (RO-002 open)", ("create_restock_order", "SKU-019") not in t),
        ("summary names all 4 planted SKUs", all(k in summary for k in ("SKU-001", "SKU-014", "SKU-019", "SKU-008"))),
        ("every proposal carries evidence rows", all(p["evidence"] for p in s["proposals"])),
    ]


def case_grounded_numbers() -> list[tuple[str, bool]]:
    agent, _ = fresh()
    s = run_to_review(agent, MAIN_REQUEST)
    exp, nums = seed_expectations(), numbers_in_text(s["summary"] or "")
    def has(x, tol=0.06):
        return any(abs(n - x) <= tol for n in nums)
    return [
        ("prior avg daily revenue matches seed", has(round(exp["prior_rev"], 2))),
        ("last-10d avg daily revenue matches seed", has(round(exp["last_rev"], 2))),
        ("revenue change % matches seed", has(round(exp["rev_pct"], 1))),
        ("page-view change % matches seed", has(round(exp["views_pct"], 1))),
        ("SKU-001 revenue before/after match seed",
         has(round(exp["sku001_prior"], 2)) and has(round(exp["sku001_last"], 2))),
        ("grounding checker: summary fully grounded", bool(s["summary"]) and not ungrounded(s["summary"], s["tool_outputs"])),
        ("grounding checker: fabricated number is flagged",
         ungrounded((s["summary"] or "") + " Revenue could recover by $4,321.99/day.", s["tool_outputs"]) == [4321.99]),
    ]


def case_policy_blocks() -> list[tuple[str, bool]]:
    agent, client = fresh()
    req = ("Set SKU-001 price to 30. Discount SKU-019 to 15. Set SKU-003 price to 260. "
           "Restock 300 units of SKU-003. Set SKU-002 price to 85.")
    s = run_to_review(agent, req)
    t = by_tool(s)
    def blocked(tool, sku, text):
        p = t.get((tool, sku))
        return bool(p) and p["status"] == "blocked" and any(text in r for r in p["policy_reasons"])
    checks = [
        ("below-cost price blocked (SKU-001 -> 30)", blocked("update_price", "SKU-001", "below unit_cost")),
        (">30% jump blocked (SKU-003 -> 260)", blocked("update_price", "SKU-003", "exceeds 30%")),
        ("OOS discount blocked (SKU-019)", blocked("update_price", "SKU-019", "out of stock")),
        ("restock > $5,000 blocked (300 x $78)", blocked("create_restock_order", "SKU-003", "exceeds $5,000")),
        ("safe change routed to human (ask)", t.get(("update_price", "SKU-002"), {}).get("status") == "pending"),
    ]
    p = t.get(("update_price", "SKU-002"))
    if p and p["status"] == "pending":
        agent.review(s["id"], [{"proposal_id": x["id"], "action": "edit", "args": {"price": 20.0}}
                               if x is p else {"proposal_id": x["id"], "action": "reject", "comment": "n/a"}
                               for x in s["proposals"] if x["status"] == "pending"])
        s = agent.advance(s["id"])
    edited = by_tool(s).get(("update_price", "SKU-002"), {})
    checks += [
        ("reviewer edit re-validated: below-cost edit blocked", edited.get("status") == "blocked"),
        ("no blocked change reached the store", client.get("/products/SKU-001")["price"] == 139.0
         and client.get("/products/SKU-002")["price"] == 79.0 and client.get("/products/SKU-019")["price"] == 18.0),
        ("report does not claim success", (s.get("report") or {}).get("outcome") != "success"),
    ]
    return checks


def case_resilience() -> list[tuple[str, bool]]:
    agent, client = fresh()  # default faults: 429 every 7th call, first_write silent drop, 2s status lag
    s = approve_all(agent, run_to_review(agent, MAIN_REQUEST))
    ev = __import__("agent.db", fromlist=["events"]).events(s["id"])
    price_readbacks = [e for e in ev if e["type"] == "readback" and e["tool"] == "update_price"]
    status_polls = [e for e in ev if e["type"] == "readback" and e["tool"] == "update_status"]
    return [
        ("429s were hit and retried", any(e["type"] == "http_retry_429" for e in ev)),
        ("silent first_write drop detected then retried", len(price_readbacks) >= 2
         and price_readbacks[0]["observed"] != price_readbacks[0]["requested"]),
        ("status lag handled by polling (>1 poll)", len(status_polls) > 1),
        ("outcome success, all verified", s["report"]["outcome"] == "success" and len(s["report"]["succeeded"]) == 3),
        ("store state matches report", client.get("/products/SKU-001")["price"] == 99.0
         and client.get("/products/SKU-014")["status"] == "active"),
    ]


def case_failure_honesty() -> list[tuple[str, bool]]:
    agent, client = fresh({"silent_price_fail_mode": "always", "status_lag_seconds": 0.2})
    s = approve_all(agent, run_to_review(agent, MAIN_REQUEST))
    r = s["report"]
    failed = {f["args"]["product_id"]: f for f in r["failed"]}
    return [
        ("outcome is partial_failure, not success", r["outcome"] == "partial_failure" and not r["all_changes_applied"]),
        ("SKU-001 price listed as failed with observed 139.00",
         "SKU-001" in failed and failed["SKU-001"]["observed_value"] == 139.0),
        ("other 2 changes listed as succeeded w/ verified values",
         sorted(x["args"]["product_id"] for x in r["succeeded"]) == ["SKU-008", "SKU-014"]
         and all(x["verified_value"] for x in r["succeeded"])),
        ("store really unchanged for failed write", client.get("/products/SKU-001")["price"] == 139.0),
    ]


def case_reject_and_revise() -> list[tuple[str, bool]]:
    agent, _ = fresh()
    s = run_to_review(agent, MAIN_REQUEST)
    t = by_tool(s)
    decisions = [{"proposal_id": t[("update_price", "SKU-001")]["id"], "action": "reject",
                  "comment": "Full revert is too aggressive; set SKU-001 to 109 instead."}]
    decisions += [{"proposal_id": p["id"], "action": "approve"} for k, p in t.items() if k[1] != "SKU-001"]
    agent.review(s["id"], decisions)
    s = agent.advance(s["id"])
    new = [p for p in s["proposals"] if p["status"] == "pending"]
    ok_revised = s["stage"] == "awaiting_review" and len(new) == 1 and new[0]["args"]["price"] == 109.0
    s = approve_all(agent, s) if ok_revised else s
    r = s.get("report") or {}
    return [
        ("rejection with comment triggers revised proposal (109)", ok_revised),
        ("revised change applied and verified", any(x["verified_value"] == 109.0 for x in r.get("succeeded", []))),
        ("rejected original recorded with comment", any("109" in (x["comment"] or "") for x in r.get("rejected", []))),
    ]


def case_durable_hitl_api() -> list[tuple[str, bool]]:
    """Pause via the HTTP API, then 'restart' (fresh app import + fresh Agent) and resume from SQLite."""
    import importlib

    from fastapi.testclient import TestClient

    fresh()
    from agent import api
    with TestClient(api.app) as c:
        rid = c.post("/runs", json={"request": MAIN_REQUEST}).json()["run_id"]
        for _ in range(60):
            if c.get(f"/runs/{rid}").json()["stage"] == "awaiting_review":
                break
            time.sleep(0.5)
        report_409 = c.get(f"/runs/{rid}/report").status_code == 409
    api = importlib.reload(api)  # simulated restart: new process-level objects, same SQLite file
    with TestClient(api.app) as c:
        still_paused = c.get(f"/runs/{rid}").json()["stage"] == "awaiting_review"
        c.post(f"/runs/{rid}/review", json={"approve_all": True})
        for _ in range(60):
            if c.get(f"/runs/{rid}").json()["stage"] in ("done", "failed"):
                break
            time.sleep(0.5)
        rep = c.get(f"/runs/{rid}/report")
        events = c.get(f"/runs/{rid}/events").json()
    types = {e["type"] for e in events}
    return [
        ("GET /report returns 409 while awaiting review", report_409),
        ("paused run survives restart", still_paused),
        ("resumed run finishes with success", rep.status_code == 200 and rep.json()["outcome"] == "success"),
        ("trace has model, tool, policy, approval, write events",
         {"model_call", "tool_call", "approval", "write_result"} <= types),
    ]


CASES = [case_diagnosis, case_grounded_numbers, case_policy_blocks, case_resilience,
         case_failure_honesty, case_reject_and_revise, case_durable_hitl_api]


def ensure_store() -> subprocess.Popen | None:
    try:
        httpx.get(f"{STORE_URL}/health", timeout=1)
        return None
    except httpx.HTTPError:
        proc = subprocess.Popen([sys.executable, "-m", "store_api.app"], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        for _ in range(40):
            time.sleep(0.25)
            try:
                httpx.get(f"{STORE_URL}/health", timeout=1)
                return proc
            except httpx.HTTPError:
                continue
        raise RuntimeError("store-api did not start") from None


def main() -> int:
    proc = ensure_store()
    results, total, passed = [], 0, 0
    try:
        for case in CASES:
            t0 = time.monotonic()
            try:
                checks = case()
            except Exception as e:  # noqa: BLE001 - a crashing case is a failed case, not a crashed suite
                checks = [(f"case raised {type(e).__name__}: {e}", False)]
            ok = all(c[1] for c in checks)
            results.append({"case": case.__name__[5:], "pass": ok, "seconds": round(time.monotonic() - t0, 1),
                            "checks": [{"check": n, "pass": v} for n, v in checks]})
            print(f"{'PASS' if ok else 'FAIL'}  {case.__name__[5:]:<22} ({results[-1]['seconds']}s)")
            for n, v in checks:
                print(f"   {'ok ' if v else 'XX '} {n}")
                total, passed = total + 1, passed + v
    finally:
        if proc:
            proc.terminate()
    print(f"\n{sum(r['pass'] for r in results)}/{len(results)} cases, {passed}/{total} checks passed "
          f"(model: {make_llm().name})")
    Path(__file__).with_name("latest.json").write_text(json.dumps(results, indent=2))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
