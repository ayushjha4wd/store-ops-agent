"""FastAPI service exposing the agent. Runs execute in background threads; state lives in SQLite."""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent import db
from agent.llm import make_llm
from agent.runner import Agent

agent = Agent(make_llm())
_run_lock = threading.Lock()


def _bg(run_id: str) -> None:
    def work():
        with _run_lock:  # one run advances at a time: simple, avoids interleaved store writes
            agent.advance(run_id)
    threading.Thread(target=work, daemon=True).start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for state in db.runs_in_stage("investigating", "applying"):  # resume after restart
        db.add_event(state["id"], "resumed_after_restart", stage=state["stage"])
        _bg(state["id"])
    yield


app = FastAPI(title="Store Ops Agent", lifespan=lifespan)


class RunRequest(BaseModel):
    request: str


class Decision(BaseModel):
    proposal_id: str
    action: Literal["approve", "edit", "reject"]
    args: dict | None = None
    comment: str | None = None


class ReviewRequest(BaseModel):
    decisions: list[Decision] = []
    approve_all: bool = False


def _get(run_id: str) -> dict:
    state = db.load_run(run_id)
    if state is None:
        raise HTTPException(404, "run not found")
    return state


@app.post("/runs")
def create_run(body: RunRequest) -> dict:
    state = agent.start(body.request)
    _bg(state["id"])
    return {"run_id": state["id"], "stage": state["stage"]}


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    s = _get(run_id)
    return {"run_id": s["id"], "request": s["request"], "stage": s["stage"], "model": s["model"],
            "summary": s["summary"], "proposals": s["proposals"], "error": s.get("error")}


@app.get("/runs/{run_id}/events")
def get_events(run_id: str) -> list[dict]:
    _get(run_id)
    return db.events(run_id)


@app.post("/runs/{run_id}/review")
def review(run_id: str, body: ReviewRequest) -> dict:
    s = _get(run_id)
    decisions = [d.model_dump() for d in body.decisions]
    if body.approve_all:
        decided = {d["proposal_id"] for d in decisions}
        decisions += [{"proposal_id": p["id"], "action": "approve"} for p in s["proposals"]
                      if p["status"] == "pending" and p["id"] not in decided]
    try:
        s = agent.review(run_id, decisions)
    except (ValueError, KeyError) as e:
        raise HTTPException(409, str(e)) from e
    if s["stage"] in ("investigating", "applying"):
        _bg(run_id)
    return {"run_id": run_id, "stage": s["stage"],
            "proposals": [{k: p[k] for k in ("id", "tool", "args", "status", "policy_reasons")}
                          for p in s["proposals"]]}


@app.get("/runs/{run_id}/report")
def report(run_id: str) -> dict:
    s = _get(run_id)
    if s["stage"] not in ("done", "failed"):
        raise HTTPException(409, f"run is {s['stage']}")
    return s["report"]


def run() -> None:
    uvicorn.run("agent.api:app", host="127.0.0.1", port=int(os.environ.get("AGENT_PORT", "8200")))
