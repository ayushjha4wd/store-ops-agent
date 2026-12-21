"""Thin HTTP client for the mock store. Only transport concerns live here (429 backoff)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

STORE_URL = os.environ.get("STORE_API_URL", "http://127.0.0.1:8100")


class StoreError(Exception):
    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class StoreClient:
    def __init__(self, base_url: str = STORE_URL, max_retries: int = 5, on_retry=None) -> None:
        self.http = httpx.Client(base_url=base_url, timeout=10.0)
        self.max_retries = max_retries
        self.on_retry = on_retry or (lambda **_: None)

    def request(self, method: str, path: str, **kw: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            resp = self.http.request(method, path, **kw)
            if resp.status_code == 429 and attempt < self.max_retries:
                wait = float(resp.headers.get("Retry-After", "1")) * (1.5**attempt)
                wait = min(wait, 8.0) * float(os.environ.get("AGENT_BACKOFF_SCALE", "1"))
                self.on_retry(method=method, path=path, attempt=attempt + 1, wait_s=wait)
                time.sleep(wait)
                continue
            if resp.status_code >= 400:
                try:
                    detail = resp.json().get("detail")
                except ValueError:
                    detail = resp.text
                raise StoreError(resp.status_code, detail)
            return resp.json()
        raise StoreError(429, "rate limited after retries")

    def get(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params={k: v for k, v in params.items() if v is not None})

    # admin helpers (evals only)
    def reset(self) -> None:
        self.request("POST", "/admin/reset")

    def set_faults(self, **faults: Any) -> None:
        self.request("POST", "/admin/faults", json=faults)
