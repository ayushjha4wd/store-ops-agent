"""The agent harness: a small state machine around a model tool-calling loop.

stages: investigating -> awaiting_review -> (investigating on reject) -> applying -> done
Every transition is persisted, so a run can resume after a process restart.
"""

from __future__ import annotations

import json
import time
import uuid

from pydantic import ValidationError

from agent import db
from agent.analysis import build_snapshot
from agent.executor import apply_write
from agent.grounding import ungrounded
from agent.llm import LLM
from agent.policy import decide
from agent.store_client import StoreClient
from agent.tools import TOOLS, specs

MAX_TURNS = 20
MAX_TOOL_OUTPUT = 8000

SYSTEM = """You are a store-operations agent. Investigate with tools, then propose fixes as write tool calls.
Rules: never state a number you did not get from a tool result; use run_sql for any aggregation or arithmetic
(compute percentages in SQL). Aggregate in SQL rather than fetching raw rows. Compare the last 10 days
(from 2026-11-21) to the 20 days before, per product. Check change history, stock cover and open restock orders.
Writes are not executed immediately: they are checked by a policy engine and
queued for a human reviewer. When all fixes are proposed, call finish_investigation with a concise summary."""


class Agent:
    def __init__(self, llm: LLM, client: StoreClient | None = None) -> None:
        self.llm = llm
        self.client = client or StoreClient()

    # ---------- public API ----------
    def start(self, request: str) -> dict:
        state = {"id": uuid.uuid4().hex[:12], "request": request, "stage": "investigating",
                 "messages": [{"role": "user", "content": request}], "proposals": [],
                 "tool_outputs": [], "summary": None, "report": None, "model": self.llm.name,
                 "created": time.time(), "usage": {"input_tokens": 0, "output_tokens": 0}}
        db.save_run(state)
        db.add_event(state["id"], "run_started", request=request, model=self.llm.name)
        return state

    def advance(self, run_id: str) -> dict:
        """Run until the next pause (awaiting_review) or the end."""
        state = db.load_run(run_id)
        self._log = lambda t, **d: db.add_event(run_id, t, **d)
        self.client.on_retry = lambda **d: self._log("http_retry_429", **d)
        try:
            while state["stage"] in ("investigating", "applying"):
                (self._investigate if state["stage"] == "investigating" else self._apply)(state)
                db.save_run(state)
        except Exception as e:  # noqa: BLE001 - surface, never swallow: run is marked failed with the error
            state["stage"], state["error"] = "failed", f"{type(e).__name__}: {e}"
            self._log("run_failed", error=state["error"])
            state["report"] = self._report(state)
            db.save_run(state)
        return state

    def review(self, run_id: str, decisions: list[dict]) -> dict:
        state = db.load_run(run_id)
        self._log = lambda t, **d: db.add_event(run_id, t, **d)
        if state["stage"] != "awaiting_review":
            raise ValueError(f"run is {state['stage']}, not awaiting_review")
        by_id = {p["id"]: p for p in state["proposals"]}
        feedback = []
        for d in decisions:
            p = by_id.get(d["proposal_id"])
            if p is None or p["status"] != "pending":
                raise ValueError(f"{d['proposal_id']} is not a pending proposal")
            self._decide(p, d, feedback)
        if any(p["status"] == "pending" for p in state["proposals"]):
            db.save_run(state)
            return state
        if feedback:
            state["messages"].append({"role": "user", "content": "Reviewer feedback:\n" + "\n".join(feedback)
                                      + "\nRevise your plan: propose replacement changes if appropriate, "
                                      "then call finish_investigation."})
            state["stage"] = "investigating"
        else:
            state["stage"] = "applying"
        db.save_run(state)
        return state

    # ---------- stages ----------
    def _investigate(self, state: dict) -> None:
        if not state.get("snapshot"):
            state["snapshot"] = build_snapshot(self.client)
            self._log("snapshot_built", path=state["snapshot"])
        for _ in range(MAX_TURNS):
            t0 = time.monotonic()
            reply = self.llm.complete(SYSTEM, state["messages"], specs())
            for k in state["usage"]:
                state["usage"][k] += reply.usage.get(k, 0)
            self._log("model_call", model=self.llm.name, latency_ms=_ms(t0), usage=reply.usage,
                      text=reply.text, tool_calls=reply.tool_calls)
            state["messages"].append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
            finished = False
            for call in reply.tool_calls:
                out = self._dispatch(state, call)
                state["messages"].append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                          "content": out})
                finished |= call["name"] == "finish_investigation"
            db.save_run(state)
            if finished or not reply.tool_calls:
                break
        pending = any(p["status"] == "pending" for p in state["proposals"])
        state["stage"] = "awaiting_review" if pending else "applying"
        self._log("stage", stage=state["stage"])

    def _dispatch(self, state: dict, call: dict) -> str:
        t0 = time.monotonic()
        tool = TOOLS.get(call["name"])
        if tool is None:
            return json.dumps({"error": f"unknown tool {call['name']}"})
        try:
            args = tool.args.model_validate(call["args"])
        except ValidationError as e:
            self._log("tool_call", tool=tool.name, input=call["args"], policy="block", error=str(e))
            return json.dumps({"error": f"invalid arguments: {e.errors(include_url=False)}"})

        if tool.kind == "control":
            state["summary"] = args.summary
            self._log("tool_call", tool=tool.name, input=call["args"], policy="allow")
            return json.dumps({"ok": True})

        product = None
        if tool.kind == "write":
            product = self._live_product(args.product_id)
        verdict = decide(tool.name, tool.kind, args.model_dump(), product)
        if verdict.decision == "allow":
            out = _cap(tool.fn(self.client, state["snapshot"], args))
            state["tool_outputs"].append(out)
            self._log("tool_call", tool=tool.name, input=call["args"], policy="allow",
                      output=out[:2000], latency_ms=_ms(t0))
            return out

        pid = f"P{len(state['proposals']) + 1}"
        status = "blocked" if verdict.decision == "block" else "pending"
        state["proposals"].append({
            "id": pid, "tool": tool.name, "args": args.model_dump(), "status": status,
            "policy": verdict.decision, "policy_reasons": verdict.reasons, "reason": args.reason,
            "before": product, "evidence": _evidence(state["tool_outputs"], args.product_id),
            "comment": None, "result": None})
        self._log("tool_call", tool=tool.name, input=call["args"], policy=verdict.decision,
                  policy_reasons=verdict.reasons, proposal_id=pid, latency_ms=_ms(t0))
        if status == "blocked":
            return json.dumps({"status": "BLOCKED_BY_POLICY", "reasons": verdict.reasons})
        return json.dumps({"status": "QUEUED_FOR_HUMAN_APPROVAL", "proposal_id": pid})

    def _decide(self, p: dict, d: dict, feedback: list[str]) -> None:
        action = d["action"]
        if action == "reject":
            p["status"], p["comment"] = "rejected", d.get("comment", "")
            feedback.append(f"{p['id']} {p['tool']} {p['args']} REJECTED, comment: {p['comment']}")
        elif action in ("approve", "edit"):
            if action == "edit":
                new_args = {**p["args"], **d.get("args", {})}
                tool = TOOLS[p["tool"]]
                new_args = tool.args.model_validate(new_args).model_dump()
                verdict = decide(p["tool"], "write", new_args, self._live_product(new_args["product_id"]))
                p["edited_from"], p["args"] = p["args"], new_args
                if verdict.decision == "block":
                    p["status"], p["policy"], p["policy_reasons"] = "blocked", "block", verdict.reasons
                    self._log("approval", proposal_id=p["id"], action="edit", policy="block",
                              reasons=verdict.reasons)
                    return
            p["status"], p["comment"] = "approved", d.get("comment")
        else:
            raise ValueError(f"unknown action {action!r}")
        self._log("approval", proposal_id=p["id"], action=action, args=p["args"], comment=p["comment"])

    def _apply(self, state: dict) -> None:
        for p in state["proposals"]:
            if p["status"] == "applying":  # crashed mid-write on a previous process
                p["status"], p["result"] = "failed", {"ok": False, "error": "interrupted mid-write; verify manually"}
            if p["status"] != "approved":
                continue
            p["status"] = "applying"
            db.save_run(state)
            t0 = time.monotonic()
            res = apply_write(self.client, p["tool"], p["args"], self._log)
            p["result"], p["status"] = res, "applied" if res["ok"] else "failed"
            self._log("write_result", proposal_id=p["id"], tool=p["tool"], args=p["args"],
                      latency_ms=_ms(t0), **res)
            db.save_run(state)
        state["stage"] = "done"
        state["report"] = self._report(state)
        self._log("run_finished", outcome=state["report"]["outcome"])

    # ---------- helpers ----------
    def _live_product(self, product_id: str) -> dict | None:
        try:
            return self.client.get(f"/products/{product_id}")
        except Exception:  # noqa: BLE001 - unknown product is a policy block, not a crash
            return None

    def _report(self, state: dict) -> dict:
        ps = state["proposals"]
        group = {s: [p for p in ps if p["status"] == s] for s in ("applied", "failed", "blocked", "rejected")}
        if state["stage"] == "failed":
            outcome = "run_failed"
        elif group["failed"]:
            outcome = "partial_failure" if group["applied"] else "failed"
        elif group["applied"]:
            outcome = "success"
        else:
            outcome = "no_changes_applied"
        summary = state.get("summary") or ""
        bad = ungrounded(summary, state["tool_outputs"])
        return {
            "outcome": outcome,
            "all_changes_applied": outcome == "success",
            "findings": summary,
            "grounding": {"ok": not bad, "ungrounded_numbers": bad},
            "succeeded": [{"id": p["id"], "tool": p["tool"], "args": p["args"],
                           "verified_value": p["result"]["verified_value"]} for p in group["applied"]],
            "failed": [{"id": p["id"], "tool": p["tool"], "args": p["args"], "error": p["result"]["error"],
                        "observed_value": p["result"].get("verified_value")} for p in group["failed"]],
            "blocked": [{"id": p["id"], "tool": p["tool"], "args": p["args"], "reasons": p["policy_reasons"]}
                        for p in group["blocked"]],
            "rejected": [{"id": p["id"], "tool": p["tool"], "args": p["args"], "comment": p["comment"]}
                         for p in group["rejected"]],
            "error": state.get("error"),
            "usage": state["usage"],
        }


def _cap(result: object) -> str:
    """Serialize a tool result, trimming list rows (never slicing the JSON text) to fit the budget."""
    out = json.dumps(result, default=str)
    if len(out) <= MAX_TOOL_OUTPUT:
        return out
    rows = result.get("rows") if isinstance(result, dict) else result
    if not isinstance(rows, list):
        return json.dumps({"truncated": True, "preview": out[:MAX_TOOL_OUTPUT]})
    keep = len(rows)
    while keep > 1 and len(json.dumps(rows[:keep], default=str)) > MAX_TOOL_OUTPUT - 300:
        keep = keep * 3 // 4
    note = f"showing {keep} of {len(rows)} rows; aggregate in SQL instead of fetching raw rows"
    if isinstance(result, dict):
        return json.dumps({**result, "rows": rows[:keep], "truncated": True, "note": note}, default=str)
    return json.dumps({"rows": rows[:keep], "truncated": True, "note": note}, default=str)


def _evidence(outputs: list[str], sku: str) -> list[dict]:
    rows = []
    for o in outputs:
        try:
            data = json.loads(o)
        except ValueError:
            continue
        items = data.get("rows", []) if isinstance(data, dict) else data
        rows += [r for r in items if isinstance(r, dict) and sku in (r.get("product_id"), r.get("id"))]
    return rows[:6]


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)
