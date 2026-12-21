"""SQLite persistence for runs and their event log. Paused runs survive restarts."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

DB_PATH = os.environ.get("AGENT_DB", "agent_runs.sqlite3")
_lock = threading.Lock()


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, state TEXT NOT NULL, updated REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS events (run_id TEXT, seq INTEGER, ts REAL, type TEXT, data TEXT,"
                " PRIMARY KEY (run_id, seq))")
    return con


def save_run(state: dict) -> None:
    with _lock, _con() as con:
        con.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)", (state["id"], json.dumps(state), time.time()))


def load_run(run_id: str) -> dict | None:
    with _lock, _con() as con:
        row = con.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
    return json.loads(row[0]) if row else None


def runs_in_stage(*stages: str) -> list[dict]:
    with _lock, _con() as con:
        rows = con.execute("SELECT state FROM runs").fetchall()
    return [s for s in (json.loads(r[0]) for r in rows) if s["stage"] in stages]


def add_event(run_id: str, type_: str, **data) -> None:
    with _lock, _con() as con:
        seq = con.execute("SELECT coalesce(max(seq), 0) + 1 FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        con.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                    (run_id, seq, time.time(), type_, json.dumps(data, default=str)))


def events(run_id: str) -> list[dict]:
    with _lock, _con() as con:
        rows = con.execute("SELECT seq, ts, type, data FROM events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    return [{"seq": s, "ts": t, "type": ty, **json.loads(d)} for s, t, ty, d in rows]
