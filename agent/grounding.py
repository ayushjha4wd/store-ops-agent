"""Check that every number in model-written text appears in some tool output."""

from __future__ import annotations

import json
import re

_IGNORE = re.compile(r"SKU-\d{3}|CHG-\d{3}|RO-\d{3}|\d{4}-\d{2}-\d{2}(T[\d:]+Z)?")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def numbers_in_text(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _NUM.findall(_IGNORE.sub(" ", text))]


def numbers_in_outputs(outputs: list[str]) -> set[float]:
    found: set[float] = set()

    def walk(v):
        if isinstance(v, dict):
            v = list(v.values())
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            found.update(numbers_in_text(v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            found.add(float(v))

    for o in outputs:
        try:
            walk(json.loads(o))
        except ValueError:
            found.update(numbers_in_text(o))
    return found


def ungrounded(text: str, outputs: list[str]) -> list[float]:
    """Numbers in `text` with no match (abs 0.01 or 0.5% rel; sign-insensitive) in any output."""
    pool = numbers_in_outputs(outputs)
    return [x for x in numbers_in_text(text)
            if not any(abs(abs(x) - abs(p)) <= max(0.01, 0.005 * abs(p)) for p in pool)]
