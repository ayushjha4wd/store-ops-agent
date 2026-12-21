"""Read-only SQL analysis over a snapshot of store data (DuckDB, in-memory).

Protects against: writes/DDL (statement allowlist + DuckDB read-only connection to a frozen
snapshot file), runaway queries (wall-clock timeout via interrupt), huge outputs (row cap),
filesystem / network reads (external access disabled after load).
Does NOT protect against: CPU-heavy queries within the timeout, memory spikes (capped by
DuckDB memory_limit only), or stale data (snapshot is taken at run start; writes made later
are only visible through read-back tools, not SQL).
"""

from __future__ import annotations

import os
import re
import tempfile
import threading

import duckdb

from agent.store_client import StoreClient

MAX_ROWS = 200
TIMEOUT_S = 5.0
_ALLOWED = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|create|drop|alter|attach|detach|copy|install|load|pragma|"
    r"set|export|import|call)\b|read_csv|read_parquet|read_json|glob\(",
    re.IGNORECASE,
)

SCHEMA_DOC = """Tables:
  products(id, name, category, price, unit_cost, stock, status, supplier_max_restock)
  metrics(date DATE, product_id, page_views, add_to_carts, orders, revenue)  -- 2026-11-01..2026-11-30
  change_history(id, timestamp, product_id, actor, field, old_value, new_value, note)
  restock_orders(id, product_id, quantity, unit_cost, total_cost, status, created_at, reason)"""


def build_snapshot(client: StoreClient) -> str:
    """Fetch store data through the API and freeze it into a DuckDB file. Returns its path."""
    data = {
        "products": client.get("/products"),
        "metrics": client.get("/metrics"),
        "change_history": client.get("/change-history"),
        "restock_orders": client.get("/restock-orders"),
    }
    path = os.path.join(tempfile.mkdtemp(prefix="snap_"), "store.duckdb")
    con = duckdb.connect(path)
    for name, rows in data.items():
        if not rows:
            continue
        cols = list(rows[0].keys())
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM (VALUES {_values(rows, cols)}) t({', '.join(cols)})")
    con.execute("ALTER TABLE metrics ALTER date TYPE DATE")
    con.close()
    return path


def _values(rows: list[dict], cols: list[str]) -> str:
    def lit(v):
        if v is None:
            return "NULL"
        if isinstance(v, (int, float)):
            return repr(v)
        return "'" + str(v).replace("'", "''") + "'"

    return ", ".join("(" + ", ".join(lit(r[c]) for c in cols) + ")" for r in rows)


def run_sql(snapshot_path: str, query: str) -> dict:
    if not _ALLOWED.match(query) or _FORBIDDEN.search(query) or ";" in query.strip().rstrip(";"):
        return {"error": "Only a single read-only SELECT/WITH statement is allowed."}
    con = duckdb.connect(snapshot_path, read_only=True)
    con.execute("SET memory_limit='256MB'")
    con.execute("SET enable_external_access=false")
    con.execute("SET enable_progress_bar=false")
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(query.rstrip().rstrip(";"))
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except duckdb.Error as e:
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        timer.cancel()
        con.close()
    out = [{c: _jsonable(v) for c, v in zip(cols, r, strict=True)} for r in rows[:MAX_ROWS]]
    return {"columns": cols, "rows": out, "truncated": len(rows) > MAX_ROWS}


def _jsonable(v):
    if isinstance(v, float):
        return round(v, 4)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v if isinstance(v, (int, str, type(None))) else float(v)
