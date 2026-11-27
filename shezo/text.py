"""Small text helpers shared by the API, services and the grounding engine."""

from __future__ import annotations


def plural_count(count: int, one: str, many: str) -> str:
    """Render a count with the right noun: ``1 dose``, ``3 doses``."""
    return f"{count} {one if count == 1 else many}"
