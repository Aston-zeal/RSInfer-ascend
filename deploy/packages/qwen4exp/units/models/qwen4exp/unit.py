"""``models.qwen4exp``: ``model@1`` for the Qwen3.8 Flash-Next Qwen4Exp W8A8+MTP checkpoint,
plus the model's explicit multimodal and decode-block boundaries.

The forward itself lives in :mod:`models.qwen4exp.model` (assembly, weights, target and draft
orchestration) over ``layers.qwen4exp@1``; this unit reads the target's config, hands the model
the services its layers call, registers the checkpoint loader with ``state.weights@1``, sizes
the state pools and starts the model.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from .config import Qwen4ExpConfig, hf_config
from .inputs import PrefillLayout
from .model import Qwen4ExpModel

STATE_DTYPES = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16", "f16": "f16", "float16": "f16", "f32": "f32", "float32": "f32",
})


def state_dtype(key: str, value: str, auto: str) -> str:
    """A state dtype key: ``auto`` is ``auto``'s value; anything else must be bf16, f16 or f32."""
    if value == "auto":
        return auto
    if value not in STATE_DTYPES:
        raise ValueError(f"{key} = {value!r}: this package keeps states in bf16, f16 or f32 (or auto)")
    return STATE_DTYPES[value]


class Boundaries:
    """Model entry and exit operations for a worker holding Qwen4Exp checkpoint tensors."""

    def __init__(self, output_logits: Any, catalog: Any) -> None:
        self.catalog = catalog
        self._output_logits = output_logits

    def load_decoder(self, checkpoint: Any, device: Any, rank: int = 0, world_size: int = 1, group: Any = None) -> Any:
        from .decoder import load_decoder

        return load_decoder(self, checkpoint, device, rank, world_size, group)

    def ple_block(self, checkpoint: Any, layer: Any, text: Any, read_weight: Any) -> Any:
        from .ple_block import PLEBlock

        return PLEBlock(checkpoint, layer, text, read_weight)

    def linear_decode_block(self, text: Any, read_weight: Any, experts: Any) -> Any:
        from .baseline_layers import LinearDecodeBlock

        return LinearDecodeBlock(self.catalog, text, read_weight, experts)

    def sparse_decode_block(self, text: Any, read_weight: Any, experts: Any, project: Any = None) -> Any:
        from .baseline_layers import SparseDecodeBlock

        return SparseDecodeBlock(self.catalog, text, read_weight, experts, project)

    def sparse_attention(self, text: Any, read_weight: Any, project: Any = None) -> Any:
        from .sparse_attention import SparseAttention

        return SparseAttention(text, read_weight, project)

    def prepare_chat(self, hf: Any, messages: Any, processor: Any, resolve_image: Any, **template_options: Any) -> Any:
        from .chat_inputs import prepare_chat

        return prepare_chat(hf, messages, processor, resolve_image, **template_options)

    def prompt_positions(self, hf: Any, token_ids: Any, grid: Any, starts: Any) -> Any:
        from .positions import prompt_positions

        layout = PrefillLayout.from_config(hf)
        spans = zip(starts, grid.tolist() if grid is not None else [], strict=True)
        return prompt_positions(token_ids.numel(), spans, layout.merge, token_ids.device)

    def load_vision_tower(self, checkpoint: Any, device: Any) -> Any:
        from .vision import load_vision_tower

        return load_vision_tower(checkpoint, device)

    def prefill(self, hf: Any, token_ids: Any, embedding: Any, images: Any = ()) -> Any:
        layout = PrefillLayout.from_config(hf)
        return layout.residual(token_ids, embedding, images)

    def logits(self, hf: Any, residual: Any, norm: Any, down: Any, up: Any, lm_head: Any) -> Any:
        layout = PrefillLayout.from_config(hf)
        if lm_head.shape != (hf["text_config"]["vocab_size"], layout.hidden):
            raise ValueError("unexpected LM head shape")
        return self._output_logits(
            residual, norm, down, up, lm_head, layout.streams, hf["text_config"]["rms_norm_eps"],
        )


class Unit:
    SERVICES = (
        "kernels.catalog@1",
        "state.weights@1",
        "state.holder@1",
        "state.kv.paged@1",
        "state.gdn.slots@1",
        "state.qwen4exp.ple@1",
        "layers.qwen4exp@1",
        "layers.linear@1",
        "layers.embedding@1",
        "layers.norm@1",
        "hc.output_logits@1",
    )

    def __init__(self, ctx: Any, config: Any) -> None:
        hf = hf_config(config["model.path"], dict(config["model.hf_config"]))
        cfg = Qwen4ExpConfig.from_hf(hf)
        services = {name: ctx.use(name) for name in self.SERVICES}
        if config["qwen4exp.expert_parallel"]:
            group = ctx.use("comm.group@1")
            if config["sched.domains"] != 1 or group.size < 2:
                raise ValueError("expert-parallel Qwen4Exp needs one scheduler domain and a multi-rank communicator")
            services["comm.group@1"] = group
        dtype = config["model.dtype"]
        state_dtypes = {
            "kv_dtype": state_dtype("state.kv.dtype", config["state.kv.dtype"], dtype),
            "conv_dtype": state_dtype("state.gdn.conv_dtype", config["state.gdn.conv_dtype"], "bf16"),
            "ssm_dtype": state_dtype("state.gdn.ssm_dtype", config["state.gdn.ssm_dtype"],
                                     STATE_DTYPES.get(cfg.text.mamba_ssm_dtype, "f32")),
        }
        draft_tokens = config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0
        self.model = Qwen4ExpModel(
            cfg, dtype, config["state.kv.page_size"], services, state_dtypes=state_dtypes,
            draft_tokens=draft_tokens, lanes=config["batch.max_rows"] if draft_tokens else 0,
            ple_budget_bytes=config["qwen4exp.ple_max_host_bytes_per_rank"],
            checkpoint=config["model.path"], hf=hf,
        )
        ctx.register("state.weights@1", self.model.load_weights, label="load_weights")
        self.model.start()
        ctx.provide("model@1", self.model)
        ctx.provide("model.qwen4exp.boundaries@1",
                    Boundaries(ctx.use("hc.output_logits@1"), ctx.use("kernels.catalog@1")))
