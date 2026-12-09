"""Fixture ``policy.order@1`` unit for core scheduler tests (no external packages required)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.contracts.policy import ORDER, Candidate


class FixtureFcfs:
    def order(self, waiting: Sequence[Candidate]) -> list[int]:
        return [c.request for c in sorted(waiting, key=lambda c: c.arrival)]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide(ORDER, FixtureFcfs())
