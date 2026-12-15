"""Qwen4Exp PLE layer with request-aware hashing and speculative state commit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass
class PleMetadata:
    slots: torch.Tensor
    starts: torch.Tensor
    initial: torch.Tensor
    lengths: list[int]
    decode: bool
    verify: int
    track_slots: torch.Tensor
    tokens: torch.Tensor | None = None
    base_context: torch.Tensor | None = None
    conv_pool: torch.Tensor | None = None
    context_pool: torch.Tensor | None = None


class PleLayer:
    def __init__(self, kernels: Any, store: Any, text: Any, *, draft_tokens: int) -> None:
        self.kernels, self.store, self.text = kernels, store, text
        self.draft_tokens = draft_tokens
        self.host_table: Any = None
        """The host-resident ngram table (``PleHostTable``), set after the weights load: its
        rows are gathered on the host and only the gathered rows cross to the device."""
        self.metadata: PleMetadata | None = None
        # Shard names are invariant across requests.  Sorting the 128 host-table
        # entries on every forward adds Python work to the single PLE layer on
        # every decode step, so cache the resolved order after the first call.
        self._shard_names: tuple[str, ...] | None = None

    @staticmethod
    def context_base(context: torch.Tensor, initial: torch.Tensor, eos: int) -> torch.Tensor:
        """The n-gram context a request starts from when it has no history: EOS.

        The reference ``Qwen4ExpModelState`` fills a fresh request's ngram context with
        ``eos_token_id`` and only then appends its own tokens (``nvidia/model_state.py``:
        ``ngram_context.fill_(eos)`` / the last ``ngram_size - 1`` ids of ``all_token_ids``).
        The pool's unused slots are zeros, so a request without history must have its context
        replaced before hashing; otherwise the first tokens hash with a zero history and every
        one of their 16 head ids differs from the reference.
        """
        fresh = (~initial).view(-1, *([1] * (context.dim() - 1)))
        return torch.where(fresh, torch.full_like(context, int(eos)), context)

    def prepare(self, batch: Any, plan: Any, key: Any) -> None:
        del key
        if not self.text.ple_layer_ids:
            # A layer subset without the PLE layer (serve --layers 1) has no PLE state, so the
            # batch carries no slot mapping and this layer never runs; skipping is the only
            # correct behaviour there.
            self.metadata = None
            return
        buffers = batch.binding.buffers()
        if "slots.qwen4exp.ple" not in buffers:
            raise RuntimeError(
                "the config declares PLE layer(s) "
                f"{list(self.text.ple_layer_ids)} but the batch has no 'slots.qwen4exp.ple' "
                "mapping: the PLE state unit did not declare its slots")
        rows = [int(v) for v in plan.rows.values()]
        counts = [int(v) for v in plan.num_tokens.values()]
        starts = [int(v) for v in plan.positions.values()]
        mapping = buffers["slots.qwen4exp.ple"]
        device = mapping.device
        row_index = torch.tensor(rows, device=device, dtype=torch.long) + 1
        slots = mapping[row_index].long()
        track_rows, track_dst, _ = batch.track("qwen4exp.ple")
        by_row = {r: d for r, d in zip(track_rows, track_dst, strict=True)}
        track = torch.tensor([by_row.get(r, -1) + 1 for r in rows], device=device, dtype=torch.long)
        self.metadata = PleMetadata(
            slots,
            torch.cat((torch.zeros(1, device=device, dtype=torch.long),
                       torch.cumsum(torch.tensor(counts, device=device), 0))),
            torch.tensor([v > 0 for v in starts], device=device, dtype=torch.bool),
            counts,
            plan.phase == "decode" and not plan.draft_tokens,
            int(plan.draft_tokens) if plan.phase == "decode" else 0,
            track,
        )

    def fetch(self, input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        if self.metadata is not None:
            self.metadata.tokens = input_ids

    def resolve(self, states) -> dict[str, Any]:
        shape = {"hidden": self.text.hidden, "streams": self.text.hc_streams}
        calls = {phase: {name: shape for name in (
            "qwen4exp.ple_hash@1", "qwen4exp.ple_lookup@1", "qwen4exp.ple_project@1", "qwen4exp.ple_conv@1",
            "qwen4exp.ple_conv_verify@1", "qwen4exp.ple_commit@1", "qwen4exp.context_after@1",
        )} for phase in ("prefill", "decode")}
        return self.kernels.resolve(calls)

    def forward(self, layer: int, hidden: torch.Tensor, weights: Mapping[str, torch.Tensor],
                input_ids: torch.Tensor | None = None) -> torch.Tensor:
        m = self.metadata
        if m is None:
            raise RuntimeError("PLE layer ran before prepare")
        if input_ids is not None:
            m.tokens = input_ids
        if m.tokens is None:
            raise RuntimeError("PLE layer ran before prepare/fetch")
        text = self.text
        cache = self.store.bind(layer).buffers()
        context, conv = cache["context"], cache["conv"]
        m.conv_pool, m.context_pool = conv, context
        base = context.index_select(0, m.slots).clone()
        if int(m.initial.numel()) != int(base.shape[0]):
            raise RuntimeError("the PLE initial-state flags do not match the request rows")
        base = self.context_base(base, m.initial, text.eos)
        m.base_context = base
        if self._shard_names is None:
            self._shard_names = tuple(sorted(
                (name for name in weights if name.startswith("ple.ple_embedding.ngram_embedding.shard_")),
                key=lambda name: int(name.rsplit("_", 1)[1].split(".")[0]),
            ))
        shard_names = self._shard_names
        phase = "decode" if m.decode or m.verify else "prefill"
        ids = self.kernels(phase, "qwen4exp.ple_hash@1")(
            m.tokens, m.starts, base, weights["ple.ple_embedding.layer_multipliers"],
            weights["ple.ple_embedding.ngram_heads_vocab_sizes"], weights["ple.ple_embedding.ngram_heads_offsets"],
            text.eos, text.heads_per_ngram, text.ngram,
        )
        if self.host_table is not None:
            # The table is host memory (the reference's engram cpu_offload): gather this step's
            # rows on the host, move only those (tokens x heads*width) to the device.
            embeddings = self.host_table.gather(ids.detach().to("cpu"))
            embeddings = embeddings.to(device=hidden.device, dtype=hidden.dtype)
        else:
            if not shard_names:
                raise RuntimeError("the PLE layer has neither a host table nor device shards")
            embeddings = self.kernels(phase, "qwen4exp.ple_lookup@1")(ids, [weights[name] for name in shard_names])
        normalized, gated = self.kernels(phase, "qwen4exp.ple_project@1")(
            hidden, embeddings,
            [weights["ple." + name] for name in ("key_proj.weight", "value_proj.weight", "norm_key.weight",
                                                   "norm_query.weight", "norm_conv.weight")],
            streams=text.hc_streams, hidden_size=text.hidden, eps=text.eps,
        )
        conv_w = weights["ple.conv1d.weight"].squeeze(1)
        if m.verify:
            conv_out = self.kernels("decode", "qwen4exp.ple_conv_verify@1")(
                normalized, conv, m.slots, conv_w, dilation=text.ngram, steps=m.verify,
            )
        else:
            base_history = (text.ple_conv - 1) * text.ngram
            conv_out = self.kernels(phase, "qwen4exp.ple_conv@1")(
                normalized, conv[..., :base_history], m.slots, m.starts, m.initial, conv_w,
                dilation=text.ngram, decode=m.decode,
            )
            updated = self.kernels(phase, "qwen4exp.context_after@1")(base, m.tokens, m.lengths, text.eos)
            context[m.slots] = updated
        return gated + conv_out

    def commit(self, steps: torch.Tensor, track_steps: torch.Tensor) -> None:
        m = self.metadata
        if m is None or not m.verify:
            return
        if m.tokens is None or m.base_context is None:
            raise RuntimeError("PLE verify commit is missing its inputs")
        if m.conv_pool is None or m.context_pool is None:
            raise RuntimeError("PLE verify commit is missing its state pools")
        conv = m.conv_pool
        context = m.context_pool
        self.kernels("decode", "qwen4exp.ple_commit@1")(
            conv, m.slots, steps, m.track_slots, track_steps, verify_width=m.verify,
        )
        # Every row owns a full verify window, even when only its first token survived.
        base = m.base_context
        rows = m.tokens.reshape(base.shape[0], m.verify)
        joined = torch.cat((base, rows), dim=1)
        columns = torch.arange(base.shape[1], device=base.device)

        def suffix(indices: torch.Tensor) -> torch.Tensor:
            offsets = indices.long().clamp_min(0).view(-1, 1) + 1 + columns
            tail = joined.gather(1, offsets)
            reset = torch.where(tail == self.text.eos, columns, -1).amax(dim=1, keepdim=True)
            return torch.where(columns < reset, self.text.eos, tail)

        context[m.slots] = suffix(steps)
        valid = (m.track_slots > 0) & (track_steps >= 0)
        if valid.any():
            context[m.track_slots[valid]] = suffix(track_steps)[valid]

    def release_graphs(self) -> None:
        self.metadata = None
