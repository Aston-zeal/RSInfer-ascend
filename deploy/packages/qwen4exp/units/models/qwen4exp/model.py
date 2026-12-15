"""Thin Qwen4Exp model assembly and target/MTP forward orchestration."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import torch

from core.contracts.model import Assembly
from core.contracts.multimodal import VisionImage
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl

from .config import Qwen4ExpConfig, assert_ple_layer_subset
from .schema import MAIN, MTP, ple_shard_specs
from .weights import CheckpointMapper, PleHostTable, declarations


def states(cfg: Qwen4ExpConfig, dtype: str, page_size: int, *, draft_tokens: int = 0,
           kv_dtype: str | None = None, conv_dtype: str | None = None, ssm_dtype: str = "f32") -> list[StateDecl]:
    text = cfg.text
    assert_ple_layer_subset(text)
    if page_size < 4 or page_size % text.indexer_compress:
        raise ValueError("QSA pages must contain a whole number of four-token groups")
    out: list[StateDecl] = []
    kv = ((page_size, text.kv_heads, text.head_dim), kv_dtype or dtype)
    raw = ((page_size, text.indexer_dim), kv_dtype or dtype)
    compressed = ((page_size // text.indexer_compress, text.indexer_dim), kv_dtype or dtype)
    for layer, kind in enumerate(text.layer_types):
        if kind == "full_attention":
            out.append(StateDecl("kv.paged", layer, {"k": kv, "v": kv, "index_raw": raw,
                                                       "index_compressed": compressed}, "request", tokens_per_item=page_size))
        else:
            temporal = (text.linear_value_heads, text.linear_value_dim, text.linear_key_dim)
            out.append(StateDecl("gdn.slots", layer, {
                "conv": ((text.gdn_qkv_width, text.linear_conv - 1), conv_dtype or dtype),
                "temporal": (temporal, ssm_dtype),
            }, "slot"))
        if layer + 1 in text.ple_layer_ids:
            # The convolution state holds the whole window a verify step needs: the base window
            # plus the step's own tokens, so a candidate's window is a suffix of the pool.
            out.append(StateDecl("qwen4exp.ple", layer, {
                "conv": ((text.residual_width, (text.ple_conv - 1) * text.ngram + draft_tokens), dtype),
                "context": ((text.ngram - 1,), "i64"),
            }, "slot", checkpoint_mode="snapshot", slots_per_request=2))
    if draft_tokens:
        out.append(StateDecl("kv.paged", text.layers, {"k": kv, "v": kv, "index_raw": raw,
                                                       "index_compressed": compressed}, "request", tokens_per_item=page_size))
    return out


class Qwen4ExpModel:
    def __init__(self, cfg: Qwen4ExpConfig, dtype: str, page_size: int, services: Mapping[str, Any], *,
                 draft_tokens: int = 0, lanes: int = 0, ple_shard_rows: int | None = None,
                 state_dtypes: Mapping[str, str] | None = None,
                 ple_budget_bytes: int | None = None, checkpoint: str = "",
                  hf: Mapping[str, Any] | None = None) -> None:
        self.cfg, self.text, self._dtype = cfg, cfg.text, dtype
        self.checkpoint, self.hf = checkpoint, dict(hf or {})
        self._vision_tower: Any = None
        self._vision_layout: Any = None
        self._vision_inputs: dict[int, list[tuple[int, tuple[int, int, int], torch.Tensor]]] = {}
        self._rope_offsets: dict[int, int] = {}
        self._vision_owners: dict[int, int] = {}
        self.weights = services["state.weights@1"]
        self.kv, self.gdn_states, self.ple_states = (services["state.kv.paged@1"], services["state.gdn.slots@1"],
                                                      services["state.qwen4exp.ple@1"])
        self.holder = services["state.holder@1"]
        self.layer = services["layers.qwen4exp@1"]
        self.catalog = services["kernels.catalog@1"]
        self.linear, self.embedding, self.norm = (services["layers.linear@1"], services["layers.embedding@1"],
                                                  services["layers.norm@1"])
        self.output_logits = services["hc.output_logits@1"]
        self.expert_group = services.get("comm.group@1")
        if self.expert_group is not None and self.expert_group.size == 1:
            self.expert_group = None
        self.expert_start = 0
        local = self.text.experts
        if self.expert_group is not None:
            group = self.expert_group
            if group.size > self.text.experts:
                raise ValueError("expert parallelism requires at least one routed expert per rank")
            self.expert_start = self.text.experts * group.rank // group.size
            local = self.text.experts * (group.rank + 1) // group.size - self.expert_start
        self.expert_end = self.expert_start + local
        self.draft_tokens, self.lanes = draft_tokens, lanes
        # The ngram embedding table stays in host memory (the reference runs the engram embedding
        # with cpu_offload): about 95.4 GiB for the target, gathered per token, never on the device.
        self.ple_host = (PleHostTable(ple_shard_specs(cfg, ple_shard_rows=ple_shard_rows, dtype=dtype))
                         if self.text.ple_layer_ids else None)
        self.mapper = CheckpointMapper(cfg, expert_start=self.expert_start, expert_count=local,
                                       include_mtp=bool(draft_tokens), ple_shard_rows=ple_shard_rows,
                                       dtype=dtype, host_ple=self.ple_host)
        if ple_budget_bytes is not None:
            self._check_ple_table(ple_budget_bytes)
        decls = states(cfg, dtype, page_size, draft_tokens=draft_tokens, **(state_dtypes or {}))
        self._assembly = Assembly(["layers.qwen4exp@1"] * self.text.layers, decls,
                                  declarations(cfg, expert_start=self.expert_start, expert_count=local,
                                               include_mtp=bool(draft_tokens), ple_shard_rows=ple_shard_rows, dtype=dtype))
        self.draft_backends = ("layers.qwen4exp@1",)
        self._views: list[Any] = []
        self._cached: tuple[int, list[Mapping[str, torch.Tensor]]] = (-1, [])

    @property
    def assembly(self) -> Assembly:
        return self._assembly

    @property
    def backends(self) -> Mapping[str, Any]:
        return {"layers.qwen4exp@1": self.layer}

    @property
    def stores(self) -> Mapping[str, Any]:
        # Only the kinds this layer set declares: the executor reports their capacities, and the
        # ledger rejects a kind it has no pool for (a subset without the PLE layer has none).
        declared = {decl.kind for decl in self._assembly.states}
        pools = {"kv.paged": self.kv, "gdn.slots": self.gdn_states, "qwen4exp.ple": self.ple_states}
        return {kind: store for kind, store in pools.items() if kind in declared}

    @property
    def draft_layer(self) -> int:
        return self.text.layers

    @property
    def hidden_size(self) -> int:
        # MTP consumes the target's materialized HC streams, not the collapsed LM input.
        return self.text.residual_width

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def draft_weight_prefixes(self) -> tuple[str, ...]:
        return (MTP + ".",)

    def optional_state_layers(self, draft_tokens: int) -> frozenset[int]:
        return frozenset({self.draft_layer}) if draft_tokens else frozenset()

    def start(self) -> None:
        a = self._assembly
        self.weights.declare(a.weights)
        allocated = self.weights.bind("").buffers().values()
        self.holder.size(a.states, sum(t.numel() * t.element_size() for t in allocated) + self.scratch_bytes())
        self.kv.declare([s for s in a.states if s.kind == "kv.paged"])
        self.gdn_states.declare([s for s in a.states if s.kind == "gdn.slots"])
        ple_decls = [s for s in a.states if s.kind == "qwen4exp.ple"]
        if ple_decls:
            self.ple_states.declare(ple_decls)
        self.weights.load()
        if self.ple_host is not None:
            missing = self.ple_host.missing()
            if missing:
                raise ValueError(
                    f"the weights provided no PLE shard such as {missing[0]}: the ngram table lives "
                    "in host memory and needs the real checkpoint (dummy weights cannot serve a "
                    "config with a PLE layer)")
            self.layer.set_ple_host(self.ple_host)
        self._views = [self.weights.bind(f"{MAIN}.layers.{i}.") for i in range(self.text.layers)]
        self._views.append(self.weights.bind(""))
        if self.draft_tokens:
            self._views += [self.weights.bind(MTP + "."), self.weights.bind(MTP + ".layers.0.")]

    def _check_ple_table(self, budget: int) -> None:
        """Fail closed when the host budget cannot hold the ngram table this config describes.

        The table is host memory: the reference deployment serves the engram embedding with
        ``cpu_offload``, one host copy gathered per token, with only the gathered rows crossing to
        the device. The target's table is 128 shards of 2500012 rows of 160 BF16 columns, about
        95.4 GiB, which is a host-memory budget and not a device one; a config whose table would
        not fit the budget stops at start instead of failing inside the load.
        """
        table = self.ple_host
        if table is None:
            return
        total = table.bytes()
        if total > budget:
            raise ValueError(
                f"the PLE ngram table needs {total / 2**30:.1f} GiB of host memory per rank, above "
                f"the {budget / 2**30:.1f} GiB admitted by qwen4exp.ple_max_host_bytes_per_rank")

    def ple_host_bytes(self) -> int:
        """Host memory the ngram table needs (0 without a PLE layer)."""
        return 0 if self.ple_host is None else self.ple_host.bytes()

    def ple_device_bytes(self) -> int:
        """Device bytes the PLE table adds: none; only gathered rows cross to the device."""
        return 0

    def ple_step_bytes(self, tokens: int) -> int:
        """Bytes a step's gathered rows occupy: tokens × every ngram head's row, one transfer."""
        if self.ple_host is None:
            return 0
        return tokens * self.text.ple_heads * self.text.ple_head_width * self._dtype_bytes(self._dtype)

    def scratch_bytes(self) -> int:
        if not self.draft_tokens:
            return 0
        per_step = sum(math.prod(shape) * self._dtype_bytes(dtype) for d in self._assembly.states
                       if d.kind == "gdn.slots" for shape, dtype in d.tensors.values())
        return per_step * self.lanes * self.draft_tokens

    @staticmethod
    def _dtype_bytes(dtype: str) -> int:
        return {"i8": 1, "u8": 1, "bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8}[dtype]

    def wants_weight(self, name: str) -> bool:
        return self.mapper.wants_weight(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], params: Mapping[str, torch.Tensor]) -> set[str]:
        return self.mapper.load(weights, params)

    def _all_weights(self) -> list[Mapping[str, torch.Tensor]]:
        generation = self.weights.bind("").generation
        if self._cached[0] != generation:
            self._cached = (generation, [v.buffers() for v in self._views])
        return self._cached[1]

    def _mix(self, residual: torch.Tensor, w: Mapping[str, torch.Tensor], branch: str) -> tuple[torch.Tensor, ...]:
        prefix = branch + "_hyper_connection."
        down = torch.cat((w[prefix + "input_mix_weight_down.weight"], w[prefix + "block_inject_weight.weight"]))
        return self.catalog.call("hc.mix@1", {"hidden": self.text.hidden, "streams": self.text.hc_streams,
                                               "rank": self.text.hc_rank, "bf16": int(self._dtype == "bf16")},
                                 residual, w[prefix + "hc_norm.weight"], w[prefix + "input_mix_weight_up.weight"],
                                 down, self.text.hc_streams, self.text.eps)

    def _combine(self, residual: torch.Tensor, block: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        return self.catalog.call("hc.combine@1", {"hidden": self.text.hidden, "streams": self.text.hc_streams,
                                                   "bf16": int(self._dtype == "bf16")},
                                 residual, block, injection, self.text.hc_streams)

    def _gdn(self, layer: int, block: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        qkvz = self.linear.forward(block, w["linear_attn.in_proj_qkvz.weight"])
        ba = self.linear.forward(block, w["linear_attn.in_proj_ba.weight"])
        core, z = self.layer.forward_gdn(layer, qkvz, ba, w)
        core = core.reshape(-1, core.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core = self.catalog.call("qwen4exp.gdn_norm@1", {"hidden": core.shape[-1]},
                                 core, w["linear_attn.norm.weight"], z, self.text.eps,
                                 self.text.output_gate)
        return self.linear.forward(core.reshape(block.shape[0], -1), w["linear_attn.out_proj.weight"])

    def _target(self, input_ids: torch.Tensor, positions: torch.Tensor,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        weights = self._all_weights()
        top = weights[self.text.layers]
        if inputs_embeds is None:
            if bool((input_ids == self.cfg.image_token).any()):
                raise ValueError("image placeholders require merged vision embeddings; use the multimodal input boundary")
            hidden = self.embedding.embed(input_ids, top[MAIN + ".embed_tokens.weight"])
        else:
            if inputs_embeds.shape != (input_ids.numel(), self.text.hidden):
                raise ValueError("merged embeddings must be single-stream [tokens, hidden]")
            hidden = inputs_embeds
        residual = hidden.repeat(1, self.text.hc_streams)
        for layer, kind in enumerate(self.text.layer_types):
            w = weights[layer]
            if layer + 1 in self.text.ple_layer_ids:
                residual = residual + self.layer.forward_ple(layer, residual, w, input_ids)
            block, before, injection = self._mix(residual, w, "attn")
            attn = self._gdn(layer, block, w) if kind == "linear_attention" else self.layer.forward_qsa(
                layer, block, positions, w)
            residual = self._combine(before, attn, injection)
            block, before, injection = self._mix(residual, w, "mlp")
            mlp = self.layer.forward_moe(block, w, group=self.expert_group, expert_start=self.expert_start)
            residual = self._combine(before, mlp, injection)
        return residual

    def _logits(self, residual: torch.Tensor, top: Mapping[str, torch.Tensor], *, mtp: bool = False) -> torch.Tensor:
        prefix = ("hyper_connection_mixer." if mtp else MAIN + ".hyper_connection_mixer.")
        lm_head = top["lm_head.weight"] if "lm_head.weight" in top else self._all_weights()[self.text.layers]["lm_head.weight"]
        return self.output_logits(
            residual, top[prefix + "hc_norm.weight"], top[prefix + "input_mix_weight_down.weight"],
            top[prefix + "input_mix_weight_up.weight"], lm_head, self.text.hc_streams, self.text.eps,
        )

    def _layout_for_vision(self) -> Any:
        if self._vision_layout is None:
            from .inputs import PrefillLayout

            self._vision_layout = PrefillLayout.from_config(self.hf)
        return self._vision_layout

    def _tower_for_vision(self, device: torch.device) -> Any:
        if self._vision_tower is None:
            if not self.checkpoint:
                raise ValueError("multimodal input needs the original checkpoint path")
            from .vision import load_vision_tower

            self._vision_tower = load_vision_tower(self.checkpoint, device)
        return self._vision_tower

    def _project_vision(self, image: VisionImage, embedding: torch.Tensor) -> tuple[int, tuple[int, int, int], torch.Tensor]:
        """Deserialize one validated wire image and project it with the checkpoint's vision tower."""
        if image.dtype == "f32":
            pixels = torch.frombuffer(bytearray(image.data), dtype=torch.float32)
        elif image.dtype == "bf16":
            pixels = torch.frombuffer(bytearray(image.data), dtype=torch.uint16).view(torch.bfloat16)
        else:
            raise ValueError("unsupported vision pixel dtype")
        pixels = pixels.reshape(image.shape)
        tower = self._tower_for_vision(embedding.device)
        grid = torch.tensor([image.grid], dtype=torch.long)
        rows = tower(pixels, grid)
        return image.start, image.grid, rows

    def forward_multimodal(self, input_ids: torch.Tensor, positions: torch.Tensor,
                           last_index: torch.Tensor, plan: BatchPlan) -> torch.Tensor:
        rope, merged = self._multimodal_inputs(input_ids, positions, plan)
        if merged is None:
            return self.forward(input_ids, rope, last_index)
        return self.forward_merged(input_ids, rope, last_index, merged)

    def forward_multimodal_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor,
                                  last_index: torch.Tensor, plan: BatchPlan) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep all target residuals for MTP, including intermediate verification tokens."""
        rope, merged = self._multimodal_inputs(input_ids, positions, plan)
        if plan.phase == "prefill" and plan.draft_tokens:
            self._draft_prefill_rope = (plan, rope)
        if plan.phase == "decode" and plan.draft_tokens:
            self._verify_rope: tuple[BatchPlan, torch.Tensor, torch.Tensor] | None = (plan, positions, rope)
        residual = self._target(input_ids, rope, merged)
        return self._logits(residual[last_index], self._all_weights()[self.text.layers]), residual

    def _multimodal_inputs(self, input_ids: torch.Tensor, positions: torch.Tensor,
                           plan: BatchPlan) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run merged prefill or offset-corrected decode without changing KV/PLE positions.

        Pixels arrive only on the first prefill chunk. Projected rows are cached by original
        request id until that prompt is complete. mRoPE positions are computed over the whole
        prompt before slicing each chunk; decode keeps logical token slots but shifts only the
        rotary positions by the request's signed ``following - prompt_length`` offset.
        """
        rows = [int(v) for v in plan.rows.values()]
        counts = [int(v) for v in plan.num_tokens.values()]
        starts = [int(v) for v in plan.positions.values()]
        request_ids = [int(v) for v in plan.request_ids.values()]
        if not len(rows) == len(counts) == len(starts) == len(request_ids):
            raise ValueError("multimodal plan needs row, count, start and request id per row")
        if sum(counts) != input_ids.numel():
            raise ValueError("multimodal plan rows and flat input tokens disagree")
        payloads = {int(item.row): item for item in plan.vision}
        if plan.phase == "decode":
            if payloads:
                raise ValueError("decode must not carry vision pixels")
            deltas = torch.tensor([self._rope_offsets.get(rid, 0)
                                   for rid, count in zip(request_ids, counts, strict=True) for _ in range(count)],
                                  dtype=positions.dtype, device=positions.device)
            rope = positions.unsqueeze(0).expand(3, -1) + deltas.unsqueeze(0)
            return rope, None

        if len(plan.prompt_lengths) != len(rows):
            raise ValueError("multimodal prefill needs one original prompt length per row")
        layout = self._layout_for_vision()
        embedding = self._all_weights()[self.text.layers][MAIN + ".embed_tokens.weight"]
        merged, rope_parts = [], []
        offset = 0
        for index, (row, count, planned, rid) in enumerate(zip(rows, counts, starts, request_ids, strict=True)):
            ids = input_ids[offset:offset + count]
            prompt_length = int(plan.prompt_lengths.values()[index])
            if planned >= prompt_length:
                if plan.phase != "mixed" or count != 1 or row in payloads:
                    raise ValueError("invalid decode row in multimodal prefill")
                merged.append(torch.nn.functional.embedding(ids, embedding))
                logical = positions[offset:offset + count]
                rope_parts.append((logical + self._rope_offsets.get(rid, 0)).unsqueeze(0).expand(3, -1))
                offset += count
                continue
            full_images = self._vision_inputs.get(rid)
            if row in payloads:
                item = payloads[row]
                if item.request != rid:
                    raise ValueError("vision payload request id differs from the plan")
                full_images = [self._project_vision(image, embedding) for image in item.images]
                # Bounded by scheduler rows. Reuse retires even cancelled partial prefills.
                previous = self._vision_owners.get(row)
                if previous is not None:
                    self._vision_inputs.pop(previous, None)
                    self._rope_offsets.pop(previous, None)
                self._vision_owners[row] = rid
                self._vision_inputs[rid] = full_images
                from .positions import prompt_positions

                _, following = prompt_positions(
                    prompt_length, [(start, grid) for start, grid, _ in full_images], layout.merge, ids.device)
                self._rope_offsets[rid] = following - prompt_length
            images = full_images or []
            merged_repeat = layout.residual(ids, embedding, images, prompt_offset=planned,
                                            prompt_length=prompt_length)
            merged.append(merged_repeat[:, :layout.hidden])
            if images:
                from .positions import prompt_positions

                full_positions, _ = prompt_positions(
                    prompt_length, [(start, grid) for start, grid, _ in images], layout.merge, ids.device)
                rope_parts.append(full_positions[:, planned:planned + count])
            else:
                rope_parts.append(positions[offset:offset + count].unsqueeze(0).expand(3, -1))
            if planned + count >= prompt_length and not plan.draft_tokens:
                self._vision_inputs.pop(rid, None)
            offset += count
        return torch.cat(rope_parts, dim=1), torch.cat(merged, dim=0)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        residual = self._target(input_ids, positions)
        return self._logits(residual[last_index], self._all_weights()[self.text.layers])

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor,
                       last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self._target(input_ids, positions)
        logits = self._logits(residual[last_index], self._all_weights()[self.text.layers])
        return logits, residual

    def forward_merged(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor,
                       merged_embeddings: torch.Tensor) -> torch.Tensor:
        """Multimodal integration entry after image features replace their exact placeholders."""
        residual = self._target(input_ids, positions, merged_embeddings)
        return self._logits(residual[last_index], self._all_weights()[self.text.layers])

    def draft_multimodal(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                         last_index: torch.Tensor, plan: BatchPlan) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift embeddings one token ahead while retaining the target's rotary coordinates."""
        if plan.phase == "decode":
            # Only the immediate extend shares both objects with verification.
            cached = getattr(self, "_verify_rope", None)
            self._verify_rope = None
            if cached is not None and cached[0] is plan and cached[1] is positions:
                rope = cached[2]
            else:
                rope, _ = self._multimodal_inputs(input_ids, positions, plan)
            return self.draft_forward(input_ids, rope, hidden, last_index)
        previous, rope = self._draft_prefill_rope
        del self._draft_prefill_rope
        if plan.phase != "prefill" or previous != plan:
            raise ValueError("draft extend requires the matching target prefill")
        embedding = self._all_weights()[self.text.layers][MAIN + ".embed_tokens.weight"]
        layout = self._layout_for_vision()
        chunks = []
        offset = 0
        columns = (plan.request_ids, plan.positions, plan.num_tokens, plan.prompt_lengths)
        for rid, start, count, length in zip(*(map(int, c.values()) for c in columns), strict=True):
            ids = input_ids[offset:offset + count]
            images = self._vision_inputs.get(rid, [])
            # The final sampled token is outside the prompt, never an image placeholder.
            n = count - int(start + count == length)
            if n:
                rows = layout.residual(ids[:n], embedding, images, prompt_offset=start + 1, prompt_length=length)
                chunks.append(rows[:, :layout.hidden])
            if n < count:
                chunks.append(torch.nn.functional.embedding(ids[n:], embedding))
                self._vision_inputs.pop(rid, None)
            offset += count
        if offset != input_ids.numel():
            raise ValueError("shifted draft tokens disagree with the prompt chunks")
        return self.draft_forward(input_ids, rope, hidden, last_index, torch.cat(chunks))

    def draft_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                      last_index: torch.Tensor, merged_embeddings: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.draft_tokens:
            raise RuntimeError("MTP draft called while speculation is disabled")
        weights = self._all_weights()
        top, mtp, layer = weights[self.text.layers], weights[-2], weights[-1]
        embeds = (self.embedding.embed(input_ids, top[MAIN + ".embed_tokens.weight"])
                  if merged_embeddings is None else merged_embeddings)
        embeds = self.norm.gemma_rms(embeds, mtp["pre_fc_norm_embedding.weight"], self.text.eps)
        embeds = self.linear.forward(embeds, mtp["fc_embedding.weight"])
        hidden = self.norm.gemma_rms(hidden, mtp["pre_fc_norm_hidden.weight"], self.text.eps)
        hidden = hidden.view(-1, self.text.hc_streams, self.text.hidden)
        hidden = self.linear.forward(hidden, mtp["fc_hidden.weight"])
        residual = (embeds.unsqueeze(-2) + hidden).flatten(-2)
        block, before, injection = self._mix(residual, layer, "attn")
        attn = self.layer.forward_qsa(self.draft_layer, block, positions, layer)
        residual = self._combine(before, attn, injection)
        block, before, injection = self._mix(residual, layer, "mlp")
        mlp = self.layer.forward_moe(block, layer, group=self.expert_group, expert_start=self.expert_start)
        residual = self._combine(before, mlp, injection)
        selected = residual[last_index]
        return self._logits(selected, mtp, mtp=True), selected
