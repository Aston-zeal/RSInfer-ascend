"""Fixture ``policy.compose@1`` unit for core scheduler tests (no external packages required)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.contracts.policy import COMPOSE, StepView, Take


class FixturePrefillFirst:
    def __init__(self, min_chunk_tokens: Callable[[], int] = lambda: 0) -> None:
        self.min_chunk_tokens = min_chunk_tokens

    def compose(self, view: StepView) -> list[Take]:
        takes: list[Take] = []
        budget, rows = view.token_budget, view.free_rows
        min_chunk = self.min_chunk_tokens()
        for c in view.prefilling:
            if budget <= 0:
                break
            n = min(budget, c.prompt - c.planned)
            takes.append(Take(c.request, n))
            budget -= n
        for c in view.waiting:
            if budget <= 0 or rows <= 0:
                break
            need = c.prompt - c.planned
            if takes and need > budget and budget < min_chunk:
                break
            n = min(budget, need)
            takes.append(Take(c.request, n))
            budget -= n
            rows -= 1
        if takes:
            return takes
        return [Take(c.request, 1) for c in view.decoding]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.on_config("policy.min_chunk_tokens", lambda value: None)
        ctx.provide(COMPOSE, FixturePrefillFirst(lambda: int(config["policy.min_chunk_tokens"])))
