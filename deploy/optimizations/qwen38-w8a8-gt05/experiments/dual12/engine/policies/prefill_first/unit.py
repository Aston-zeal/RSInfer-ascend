"""``policy.compose@1``: prefill first, no mixed steps.

As sglang by default (``get_next_batch_to_run``: "Run prefill first if possible";
``enable_mixed_chunk = False``) and mini-sglang (9a91cfa, ``Scheduler._schedule_next_batch``:
the prefill batch, else the decode batch):

- If any prompt is left to compute, the step is a prefill step: first the requests already
  admitted whose prompt is partly computed (the chunked request goes first in both), then the
  waiting requests in the order policy's order, while the token budget lasts. The last one
  takes what is left of the budget, so its prompt is chunked (``PrefillAdder``).
- Otherwise every decoding request decodes one token.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.contracts.policy import COMPOSE, StepView, Take


class PrefillFirst:
    def __init__(self, min_chunk_tokens: Callable[[], int] = lambda: 0) -> None:
        self.min_chunk_tokens = min_chunk_tokens

    def compose(self, view: StepView) -> list[Take]:
        takes: list[Take] = []
        budget, rows = view.token_budget, view.free_rows
        # Admit the second prompt before the first emits a token. Keep the
        # chunk sizes of both single-request controls, including their tails.
        if (not view.decoding and len(view.prefilling)==1 and len(view.waiting)==1
                and rows>0 and view.waiting[0].planned==0
                and view.waiting[0].prompt>budget
                and view.prefilling[0].prompt-view.prefilling[0].planned<=budget):
            return [Take(view.waiting[0].request,budget)]
        if not view.decoding and len(view.prefilling)==2 and not view.waiting:
            left,right=view.prefilling
            if left.prompt-left.planned<=budget and right.prompt-right.planned>budget:
                return [Take(right.request,budget)]
            if left.prompt-left.planned<=budget and right.prompt-right.planned<=budget:
                if left.prompt-left.planned+right.prompt-right.planned>budget:
                    return [Take(left.request,left.prompt-left.planned)]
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
        ctx.provide(COMPOSE, PrefillFirst(lambda: int(config["policy.min_chunk_tokens"])))
