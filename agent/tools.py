"""Single registry of tools with typed input schemas. The LLM sees `specs()`; dispatch uses `TOOLS`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.analysis import SCHEMA_DOC, run_sql
from agent.store_client import StoreClient


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(Strict):
    pass


class ProductId(Strict):
    product_id: str = Field(pattern=r"^SKU-\d{3}$")


class SqlArgs(Strict):
    query: str = Field(description="One read-only DuckDB SELECT/WITH statement.")


class HistoryArgs(Strict):
    product_id: str | None = None

    @field_validator("product_id", mode="before")
    @classmethod
    def _blank_is_none(cls, v):  # models often send "None", "null" or "" to mean "no filter"
        return None if v in (None, "", "None", "null", "all") else v


class PriceArgs(ProductId):
    price: float = Field(gt=0)
    reason: str


class StatusArgs(ProductId):
    status: Literal["active", "hidden"]
    reason: str


class RestockArgs(ProductId):
    quantity: int = Field(gt=0)
    reason: str


class FinishArgs(Strict):
    summary: str = Field(description="Findings for the manager. Every number must come from a tool result.")


@dataclass
class Tool:
    name: str
    kind: Literal["read", "write", "control"]
    description: str
    args: type[BaseModel]
    fn: Callable[[StoreClient, str, BaseModel], object] | None = None


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("list_products", "read", "List all products (price, unit_cost, stock, status).", NoArgs,
             lambda c, s, a: c.get("/products")),
        Tool("get_product", "read", "Fetch one product's live state.", ProductId,
             lambda c, s, a: c.get(f"/products/{a.product_id}")),
        Tool("get_change_history", "read", "Price/status audit log.", HistoryArgs,
             lambda c, s, a: c.get("/change-history", product_id=a.product_id)),
        Tool("list_restock_orders", "read", "Existing restock orders.", HistoryArgs,
             lambda c, s, a: c.get("/restock-orders", product_id=a.product_id)),
        Tool("run_sql", "read", "Run read-only SQL over a store snapshot.\n" + SCHEMA_DOC, SqlArgs,
             lambda c, s, a: run_sql(s, a.query)),
        Tool("update_price", "write", "Propose a price change (requires human approval).", PriceArgs),
        Tool("update_status", "write", "Propose showing/hiding a product (requires approval).", StatusArgs),
        Tool("create_restock_order", "write", "Propose a restock order (requires approval).", RestockArgs),
        Tool("finish_investigation", "control", "Call once when all fixes are proposed.", FinishArgs),
    ]
}


def specs() -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.args.model_json_schema()}
        for t in TOOLS.values()
    ]
