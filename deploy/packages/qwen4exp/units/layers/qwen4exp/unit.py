"""Composite Qwen4Exp layer backend: GDN delegation, QSA, PLE and MoE."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from models.qwen4exp_spec import Qwen4ExpConfig, hf_config

from .moe import MoeLayer
from .ple import PleLayer
from .qsa import QsaLayer


def validate_flags(config: Any) -> None:
    """The three QSA attention modes are cumulative: reference / batched arm / batch kernel."""
    if config["qwen4exp.qsa_batch_kernel"] and not config["qwen4exp.qsa_native"]:
        raise ValueError("qwen4exp.qsa_batch_kernel needs qwen4exp.qsa_native: the split batch "
                         "kernel only replaces the decode attention of the batched arm")


class LayerBackend:
    def __init__(self, ctx: Any, config: Any, text: Any) -> None:
        self.catalog = ctx.use("kernels.catalog@1")
        self.gdn = ctx.use("layers.gdn@1")
        kernels = import_module("layers.solutions").Kernels
        prefix = lambda: kernels(self.catalog, config, "qwen4exp")  # noqa: E731
        native = any("npu" in dev.capabilities for dev in ctx.platform.devices())
        qsa_bf16 = (config["model.dtype"] in ("bf16", "bfloat16")
                    and config["state.kv.dtype"] in ("auto", "bf16", "bfloat16"))
        self.qsa = QsaLayer(self.catalog, prefix(), ctx.use("state.kv.paged@1"), text, native=native,
                            native_attention=bool(config["qwen4exp.qsa_native"]),
                            batch_kernel=bool(config["qwen4exp.qsa_batch_kernel"]),
                            gate_fused=bool(config.get("qwen4exp.qsa_gate_fused")),
                            metadata_fast=bool(config.get("qwen4exp.qsa_metadata_fast")),
                            page_size=config["state.kv.page_size"],
                            batch=min(config["sched.max_batch"], config["batch.max_rows"]),
                            bf16=qsa_bf16)
        self.ple = PleLayer(prefix(), ctx.use("state.qwen4exp.ple@1"), text,
                            draft_tokens=config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0)
        self.moe = MoeLayer(self.catalog, text)
        self.moe_kernels = prefix()

    @property
    def binding(self) -> Any:
        return self.gdn.binding

    @staticmethod
    def _merge(target: dict[str, Any], addition: Mapping[str, Any]) -> None:
        for phase, values in addition.items():
            target.setdefault(phase, {}).update(values)

    def resolve(self, states):
        shape = {"hidden": self.moe.text.hidden, "tokens": 1, "experts": self.moe.text.experts}
        calls = {phase: {name: shape for name in (
            "qwen4exp.route@1", "qwen4exp.dynamic_quant@1", "qwen4exp.float_moe@1",
            "qwen4exp.shared_float@1",
        )} for phase in ("prefill", "decode")}
        # Match MoeLayer.forward's width constraint when resolving the opt-in grouped kernel.
        for phase_calls in calls.values():
            phase_calls["moe.w8a8_experts@1"] = {**shape, "width": self.moe.text.hidden}
        out: dict[str, Any] = {}
        for resolution in (self.gdn.resolve(states), self.qsa.resolve(states), self.ple.resolve(states),
                           self.moe_kernels.resolve(calls)):
            self._merge(out, resolution)
        for values in out.values():
            values["backend"] = "qwen4exp"
        return out

    def prepare(self, batch: Any, plan: Any, key: Any) -> None:
        self.gdn.prepare(batch, plan, key)
        self.qsa.prepare(batch, plan, key)
        self.ple.prepare(batch, plan, key)

    def fetch(self, input_ids, positions) -> None:
        self.ple.fetch(input_ids, positions)

    def forward_gdn(self, layer: int, projected_qkvz, projected_ba, weights) -> Any:
        text = self.moe.text
        conv = weights["linear_attn.conv1d.weight"]
        return self.gdn.forward(
            layer, projected_qkvz, projected_ba, conv.view(conv.shape[0], conv.shape[2]), None, "silu",
            weights["linear_attn.A_log"], weights["linear_attn.dt_bias"], text.linear_key_heads,
            text.linear_value_heads, text.linear_key_dim, text.linear_value_dim,
        )

    def forward_qsa(self, layer: int, x, positions, weights) -> Any:
        return self.qsa.forward(layer, x, positions, weights)

    def forward_ple(self, layer: int, hidden, weights, input_ids) -> Any:
        return self.ple.forward(layer, hidden, weights, input_ids)

    def set_ple_host(self, table: Any) -> None:
        """Hand the model's host-resident ngram table to the PLE layer (loaded after start)."""
        self.ple.host_table = table

    def forward_moe(self, x, weights, *, group=None, expert_start=0) -> Any:
        return self.moe.forward(x, weights, group=group, expert_start=expert_start)

    def commit(self, steps, track_steps) -> None:
        self.gdn.commit(steps, track_steps)
        self.ple.commit(steps, track_steps)

    def release_graphs(self) -> None:
        self.gdn.release_graphs()
        self.ple.release_graphs()
        self.qsa.metadata = None


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        validate_flags(config)
        parsed = Qwen4ExpConfig.from_hf(hf_config(config["model.path"], dict(config["model.hf_config"])))
        ctx.provide("layers.qwen4exp@1", LayerBackend(ctx, config, parsed.text))
