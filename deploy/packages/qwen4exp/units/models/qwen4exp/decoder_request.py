"""Causal baseline forward through the checkpoint's ordered decoder blocks."""

from dataclasses import dataclass

import torch


@dataclass
class RequestState:
    owner: object
    capacity: int
    layers: list
    ples: dict
    next_position: int
    length: int = 0
    valid: bool = True


class Decoder:
    def __init__(self, boundaries, hf, embedding, blocks, ples, output_weights):
        self.boundaries = boundaries
        self.hf = hf
        self.embedding = embedding
        self.blocks = blocks
        self.ples = ples
        self.output_weights = output_weights

    def _forward(self, residual, tokens, positions, state):
        # A failed block can already have appended KV. Discard this request on failure.
        state.valid = False
        for i, (kind, block) in enumerate(self.blocks):
            if i in self.ples:
                residual, state.ples[i] = self.ples[i].forward(
                    residual, tokens, state.ples[i]
                )
            rows = []
            for j, row in enumerate(residual.split(1)):
                if kind == "full_attention":
                    out, _ = block.step(row, state.layers[i], positions[:, j : j + 1])
                else:
                    out, state.layers[i] = block.step(row, state.layers[i])
                rows.append(out)
            residual = torch.cat(rows)
        logits = self.boundaries.logits(self.hf, residual[-1:], *self.output_weights)
        state.length += len(tokens)
        state.valid = True
        return logits

    @torch.inference_mode()
    def prefill(self, token_ids, capacity, images=()):
        if token_ids.numel() < 1 or capacity < token_ids.numel():
            raise ValueError("request capacity must cover the entire nonempty prompt")
        images = tuple(images)
        token_ids = token_ids.to(self.embedding.device)
        residual = self.boundaries.prefill(self.hf, token_ids, self.embedding, images)
        grid = torch.tensor([tuple(grid) for _, grid, _ in images]) if images else None
        positions, continuation = self.boundaries.prompt_positions(
            self.hf, token_ids, grid, [start for start, _, _ in images]
        )
        state = RequestState(
            self,
            capacity,
            [
                block.initial_state(capacity)
                if kind == "full_attention"
                else block.initial_state()
                for kind, block in self.blocks
            ],
            {i: ple.initial_state() for i, ple in self.ples.items()},
            continuation,
        )
        return self._forward(residual, token_ids.tolist(), positions, state), state

    @torch.inference_mode()
    def decode(self, token, state):
        if state.owner is not self or not state.valid or state.length >= state.capacity:
            raise ValueError("foreign, invalid or full request state")
        ids = torch.tensor([token], dtype=torch.long, device=self.embedding.device)
        residual = self.boundaries.prefill(self.hf, ids, self.embedding)
        positions = ids.new_full((3, 1), state.next_position)
        logits = self._forward(residual, [token], positions, state)
        state.next_position += 1
        return logits
