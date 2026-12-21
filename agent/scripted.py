"""Deterministic stand-in for an LLM so the harness and evals run offline, with no API key.

It uses the same tool-calling interface as a real model. Each turn it reads the conversation
and picks the next step. It doesn't store anything itself, so a paused run picks up from saved
messages. It never invents numbers: proposals and summary figures come from parsing earlier
tool results. That makes it a strong baseline for the harness; it does not stand in for an LLM's
reasoning.
"""

from __future__ import annotations

import json
import math
import re

from agent.llm import Reply
from agent.policy import MAX_RESTOCK_TOTAL

Q_OVERALL = """WITH d AS (SELECT date, sum(page_views) pv, sum(revenue) rev FROM metrics GROUP BY date),
p AS (SELECT avg(pv) FILTER (WHERE date <  DATE '2026-11-21') pv0, avg(pv) FILTER (WHERE date >= DATE '2026-11-21') pv1,
             avg(rev) FILTER (WHERE date < DATE '2026-11-21') r0, avg(rev) FILTER (WHERE date >= DATE '2026-11-21') r1 FROM d)
SELECT round(r0,2) prior_avg_daily_revenue, round(r1,2) last10_avg_daily_revenue, round(100*(r1-r0)/r0,1) revenue_change_pct,
       round(pv0,1) prior_avg_daily_views, round(pv1,1) last10_avg_daily_views, round(100*(pv1-pv0)/pv0,1) views_change_pct FROM p"""

Q_PRODUCTS = """WITH a AS (SELECT product_id,
  avg(revenue) FILTER (WHERE date < DATE '2026-11-21') r0, avg(revenue) FILTER (WHERE date >= DATE '2026-11-21') r1,
  avg(orders)  FILTER (WHERE date < DATE '2026-11-21') o0, avg(orders)  FILTER (WHERE date >= DATE '2026-11-21') o1
  FROM metrics GROUP BY product_id)
SELECT product_id, round(r0,2) prior_avg_daily_revenue, round(r1,2) last10_avg_daily_revenue,
       round(r1-r0,2) revenue_delta_per_day, round(100*(r1-r0)/nullif(r0,0),1) revenue_change_pct,
       round(o0,2) prior_avg_daily_orders, round(o1,2) last10_avg_daily_orders
FROM a ORDER BY revenue_delta_per_day LIMIT 5"""

Q_STOCK = """WITH o AS (SELECT product_id, avg(orders) d FROM metrics WHERE date >= DATE '2026-11-24' GROUP BY 1),
r AS (SELECT product_id, sum(quantity) q FROM restock_orders WHERE status='open' GROUP BY 1)
SELECT p.id product_id, p.stock, round(o.d,2) avg_daily_orders_7d, round(p.stock/nullif(o.d,0),1) days_of_cover,
       p.unit_cost, p.supplier_max_restock, coalesce(r.q,0) open_restock_qty, p.status
FROM products p JOIN o ON o.product_id=p.id LEFT JOIN r ON r.product_id=p.id
WHERE p.status='active' AND p.stock/nullif(o.d,0) < 7 ORDER BY days_of_cover"""

DIRECTIVE_PRICE = re.compile(r"(?:set|discount|change|price)\s+(SKU-\d{3})\s+(?:price\s+)?to\s+\$?([\d.]+)", re.IGNORECASE)
DIRECTIVE_RESTOCK = re.compile(r"(?:restock|order)\s+(\d+)\s+(?:units\s+)?(?:of\s+)?(SKU-\d{3})", re.IGNORECASE)
DIRECTIVE_STATUS = re.compile(r"\b(hide|unhide|show)\s+(SKU-\d{3})", re.IGNORECASE)
COMMENT_PRICE = re.compile(r"(SKU-\d{3}).*?\$?(\d+(?:\.\d+)?)", re.IGNORECASE)


class ScriptedLLM:
    name = "scripted:v1"

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        results = {m["name"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
        sql = [json.loads(m["content"]) for m in messages if m["role"] == "tool" and m["name"] == "run_sql"]
        last = messages[-1]
        request = messages[0]["content"]
        usage = {"input_tokens": sum(len(str(m.get("content", ""))) // 4 for m in messages), "output_tokens": 60}

        if last["role"] == "user" and len(messages) > 1:  # reviewer feedback -> revise
            return Reply("Revising per reviewer feedback.", self._revise(last["content"]) or
                         [_call("finish_investigation", summary="Revised plan per reviewer feedback; "
                                "no replacement change proposed.")], usage)
        if any(m["role"] == "tool" and m["name"] == "finish_investigation" for m in messages):
            return Reply("Done.", [], usage)

        directives = _directives(request)
        if directives:
            if any(m["role"] == "assistant" and m.get("tool_calls") for m in messages):
                return Reply("", [_call("finish_investigation", summary="Applied requested directives.")], usage)
            return Reply("Executing the manager's explicit instructions.", directives, usage)

        plan = [("run_sql", {"query": Q_OVERALL}), ("run_sql", {"query": Q_PRODUCTS}),
                ("run_sql", {"query": Q_STOCK}), ("get_change_history", {}), ("list_restock_orders", {}),
                ("list_products", {})]
        done = len([m for m in messages if m["role"] == "tool"])
        if done < len(plan):
            name, args = plan[done]
            return Reply(f"Step {done + 1}: {name}", [_call(name, **args)], usage)
        proposals, summary = self._propose(sql, results)
        return Reply("Proposing fixes.", [*proposals, _call("finish_investigation", summary=summary)], usage)

    def _propose(self, sql: list[dict], results: dict) -> tuple[list[dict], str]:
        overall = sql[0]["rows"][0]
        movers = {r["product_id"]: r for r in sql[1]["rows"]}
        stock_rows = sql[2]["rows"]
        products = {p["id"]: p for p in results["list_products"]}
        calls, lines = [], [(
            f"Store revenue averaged ${overall['last10_avg_daily_revenue']}/day over the last 10 days vs "
            f"${overall['prior_avg_daily_revenue']}/day before ({overall['revenue_change_pct']}%), while page "
            f"views moved {overall['views_change_pct']}% ({overall['prior_avg_daily_views']} -> "
            f"{overall['last10_avg_daily_views']}/day)."
        )]
        for ev in results["get_change_history"]:
            mv = movers.get(ev["product_id"])
            if mv is None or ev["actor"].count(".") == 1:  # human actors look like first.last
                continue
            if ev["field"] == "price":
                old, new = float(ev["old_value"]), float(ev["new_value"])
                lines.append(f"{ev['product_id']} price changed {ev['old_value']} -> {ev['new_value']} by "
                             f"{ev['actor']} ({ev['note']}); its revenue went {mv['prior_avg_daily_revenue']} -> "
                             f"{mv['last10_avg_daily_revenue']}/day ({mv['revenue_change_pct']}%).")
                if new > old:
                    calls.append(_call("update_price", product_id=ev["product_id"], price=old,
                                       reason=f"Revert automated change {ev['id']}"))
            elif ev["field"] == "status" and ev["new_value"] == "hidden" and products[ev["product_id"]]["status"] == "hidden":
                lines.append(f"{ev['product_id']} was hidden by {ev['actor']} ({ev['note']}); revenue went "
                             f"{mv['prior_avg_daily_revenue']} -> {mv['last10_avg_daily_revenue']}/day.")
                calls.append(_call("update_status", product_id=ev["product_id"], status="active",
                                   reason=f"Undo unintended hide {ev['id']}"))
        for r in stock_rows:
            if r["open_restock_qty"] > 0:
                lines.append(f"{r['product_id']} has stock {r['stock']} with {r['open_restock_qty']} units already "
                             "on an open restock order; no new order proposed.")
                continue
            qty = min(r["supplier_max_restock"], math.floor(MAX_RESTOCK_TOTAL / r["unit_cost"]))
            lines.append(f"{r['product_id']} has {r['days_of_cover']} days of cover (stock {r['stock']}, "
                         f"{r['avg_daily_orders_7d']} orders/day) and no open restock order.")
            calls.append(_call("create_restock_order", product_id=r["product_id"], quantity=qty,
                               reason=f"Only {r['days_of_cover']} days of cover"))
        return calls, " ".join(lines)

    def _revise(self, feedback: str) -> list[dict]:
        calls = []
        for line in feedback.splitlines():
            if "REJECTED" in line and (m := COMMENT_PRICE.search(line.split("comment:", 1)[-1])):
                calls.append(_call("update_price", product_id=m.group(1), price=float(m.group(2)),
                                   reason="Reviewer-requested price"))
        if calls:
            calls.append(_call("finish_investigation", summary="Re-proposed price per reviewer comment."))
        return calls


def _directives(text: str) -> list[dict]:
    calls = [_call("update_price", product_id=s, price=float(p), reason="Manager instruction")
             for s, p in DIRECTIVE_PRICE.findall(text)]
    calls += [_call("create_restock_order", product_id=s, quantity=int(q), reason="Manager instruction")
              for q, s in DIRECTIVE_RESTOCK.findall(text)]
    calls += [_call("update_status", product_id=s, status="hidden" if v.lower() == "hide" else "active",
                    reason="Manager instruction") for v, s in DIRECTIVE_STATUS.findall(text)]
    return calls


_n = 0


def _call(name: str, **args) -> dict:
    global _n
    _n += 1
    return {"id": f"call_{_n}", "name": name, "args": args}
