"""Model assembly: services, weight declarations, packing, forward and MTP drafting.

The services around the model (weight/state stores, the external layer shells) are small test
doubles that follow the engine's contracts; the places where Qwen4Exp has its own code — the
checkpoint mapping, the composite layer unit, the PLE store, the model's target/draft
orchestration — are the real implementations. The routed-expert kernel is a test double too:
the production one lives in ``kernels-w8a8`` and is tested there, while this file checks that
the model calls it with the layout its own weight schema declares.

Synthetic tensors only: real weights, the NPU and the 48-layer model are verified elsewhere.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

UNITS = Path(__file__).resolve().parents[1] / "units"
sys.path.insert(0, str(UNITS))

Column = import_module("core.contracts.columns").Column
OpsUnit = import_module("kernels.qwen4exp.unit").Unit
LayerUnit = import_module("layers.qwen4exp.unit").Unit
_config = import_module("models.qwen4exp.config")
_model = import_module("models.qwen4exp.model")
_weights = import_module("models.qwen4exp.weights")
_ple = import_module("state.qwen4exp_ple")
HcUnit = import_module("kernels.hc.unit").Unit
output_logits = import_module("kernels.hc.output_head").output_logits

Qwen4ExpConfig = _config.Qwen4ExpConfig
Qwen4ExpModel = _model.Qwen4ExpModel
states = _model.states
random_tensors = _weights.random_tensors
PleSlots = _ple.PleSlots

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "i8": torch.int8, "i64": torch.int64}
PAGE = 8
DRAFT = 4


def config_dict(layers: int = 4) -> dict[str, Any]:
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": False,
        "image_token_id": 90,
        "video_token_id": 91,
        "text_config": {
            "hidden_size": 8,
            "vocab_size": 32,
            "eos_token_id": 9,
            "num_hidden_layers": layers,
            "layer_types": kinds[:layers],
            "full_attention_interval": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 3,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 5,
            "hc_count": 2,
            "hc_lowrank": 3,
            "rms_norm_eps": 1e-6,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 1000,
            "split_ngram_parts": 4,
            "heads_per_ngram": 2,
            "make_ngram_vocab_size_divisible_by": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 3,
            "ple_shard_rows": 8,
            "max_position_embeddings": 128,
            "mamba_ssm_dtype": "float32",
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 1],
                "mrope_interleaved": True,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "mtp": {
                "hybrid": True,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rope_theta": 10000,
                "mtp_use_hidden_state_from_layer": None,
            },
        },
        "vision_config": {
            "depth": 2,
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_heads": 2,
            "out_hidden_size": 8,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 1,
            "num_position_embeddings": 4,
            "deepstack_visual_indexes": [],
        },
    }


class Binding:
    def __init__(self, generation: int, tensors: dict[str, Any]) -> None:
        self.generation, self.tensors = generation, tensors

    def buffers(self) -> dict[str, Any]:
        return self.tensors


class Platform:
    def __init__(self) -> None:
        self.buffers: list[torch.Tensor] = []

    def alloc(self, nbytes: int, device: int, *, shape: tuple[int, ...] | None = None,
              dtype: str = "u8") -> torch.Tensor:
        tensor = torch.zeros((nbytes,) if shape is None else shape, dtype=DTYPES.get(dtype, torch.uint8))
        self.buffers.append(tensor)
        return tensor

    def tensor(self, buf: torch.Tensor) -> torch.Tensor:
        return buf

    def free(self, buf: torch.Tensor) -> None:
        self.buffers.remove(buf)

    def devices(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(index=0, name="cpu", total_bytes=0, capabilities=[])]


class CatalogUnitContext:
    """What the kernel, layer and PLE-store units ask of ``ctx``."""

    def __init__(self, config: dict[str, Any]) -> None:
        from core.kernels.unit import KernelCatalog

        self.config = config
        self.platform = Platform()
        self.services: dict[str, Any] = {"kernels.catalog@1": KernelCatalog([])}
        self.provided: dict[str, Any] = {}

    def use(self, name: str):
        return self.services[name]

    def provide(self, name: str, obj: object) -> None:
        self.services[name] = obj
        self.provided[name] = obj

    def register(self, registry: str, item: object, label: str | None = None):
        service: Any = self.services[registry]
        return service.register(item)

    def effect(self, setup, label: str = "effect"):
        return setup()


class WeightStore:
    """``state.weights@1``: declares, allocates, loads through the model's mapper."""

    version = "test"

    def __init__(self, checkpoint: dict[str, torch.Tensor]) -> None:
        self.checkpoint = checkpoint
        self.decls: dict[str, str] = {}
        self.tensors: dict[str, torch.Tensor] = {}
        self.generation = 0
        self.loaders: list[Any] = []
        self.wants = None

    def declare(self, decls) -> None:
        for decl in decls:
            self.decls[decl.name] = decl.format
            self.tensors[decl.name] = torch.zeros(decl.shape, dtype=DTYPES[decl.format])
        self.generation += 1

    def register(self, loader):
        self.loaders.append(loader)
        self.wants = getattr(loader, "__self__", None)

        def undo() -> None:
            self.loaders.remove(loader)

        return undo

    def bind(self, prefix: str) -> Binding:
        return Binding(self.generation, {name[len(prefix):]: tensor for name, tensor in self.tensors.items()
                                         if name.startswith(prefix)})

    def load(self) -> None:
        assert self.loaders, "the model registered no loader"
        owner = getattr(self.loaders[0], "__self__", None)
        pairs = [(name, value) for name, value in self.checkpoint.items()
                 if owner is None or owner.wants_weight(name)]
        loaded = self.loaders[0](pairs, self.tensors)
        missing = sorted(set(self.decls) - loaded)
        if missing:
            raise RuntimeError(f"the checkpoint has no weights for {missing[:8]}")


class PagedStore:
    """A paged request-state store (``state.kv.paged@1``): item ``i`` at index ``i + 1``."""

    def __init__(self, kind: str) -> None:
        self.kind, self.layers, self.count, self.generation = kind, {}, 4, 0

    def declare(self, decls) -> None:
        for decl in decls:
            # The shape of the real ``state.kv_paged`` store: a page holds ``shape[0]`` entries and
            # the buffer is ``((pages + 1) * entries, *tail)`` - slot-major, NOT one tensor per page.
            self.layers[decl.layer] = {
                name: torch.zeros(((self.count + 1) * shape[0], *shape[1:]), dtype=DTYPES[dtype])
                for name, (shape, dtype) in decl.tensors.items()
            }
        self.generation += 1

    def bind(self, layer: int) -> Binding:
        return Binding(self.generation, self.layers[layer])

    def capacity(self) -> int:
        return self.count

    def scratch(self) -> tuple[int, ...]:
        return ()

    def copy(self, src, dst) -> None:
        pass

    def clear(self, items) -> None:
        pass

    def invalidate(self) -> None:
        self.generation += 1

    def free(self) -> None:
        self.layers.clear()


class SlotStore(PagedStore):
    """A slot store (``state.gdn.slots@1``): the same contract, one item per request."""


class Holder:
    def __init__(self, items: int = 4) -> None:
        self.count = items
        self.sizes: dict[str, int] = {}

    def size(self, states, weights_bytes, **kwargs):
        self.sizes = {decl.kind: self.count for decl in states}
        return self.sizes

    def items(self, kind: str) -> int:
        return self.sizes.get(kind, 0)


class Gdn:
    """``layers.gdn@1`` test double: the recurrent core the model hands its projections to."""

    binding = Binding(0, {})

    def __init__(self, text) -> None:
        self.text = text

    def resolve(self, states):
        return {}

    def prepare(self, batch, plan, key) -> None:
        pass

    def forward(self, layer, projected_qkvz, projected_ba, conv_weights, bias, activation, A_log, dt_bias,
                num_k_heads, num_v_heads, head_k_dim, head_v_dim):
        tokens = projected_qkvz.shape[0]
        value = projected_qkvz.narrow(-1, self.text.gdn_qkv_width, self.text.gdn_value_width)
        z = projected_qkvz.narrow(-1, 0, self.text.gdn_value_width)
        return (value.view(tokens, num_v_heads, head_v_dim),
                z.view(tokens, num_v_heads, head_v_dim))

    def commit(self, steps, track_steps) -> None:
        pass

    def release_graphs(self) -> None:
        pass


class Linear:
    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight)


class Embedding:
    def embed(self, input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.long(), weight)


class Norm:
    @staticmethod
    def gemma_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        normalized = x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
        return (normalized * (1 + weight.float())).to(x.dtype)

    @staticmethod
    def rms_gated(x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float) -> torch.Tensor:
        normalized = x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
        return (normalized * (1 + weight.float()) * F.silu(z.float())).to(x.dtype)


def _w8a8_experts(tokens, scales, expert_ids, probabilities, active, weights):
    """Test double for ``moe.w8a8_experts@1`` over the layout ``weight_specs`` declares."""
    output = torch.zeros(tokens.shape, dtype=torch.float32)
    for expert in range(weights["gate"].shape[0]):
        rows = (expert_ids == expert) & active.unsqueeze(-1)
        if not rows.any():
            continue
        row_index = rows.any(-1).nonzero().flatten()
        inputs = tokens[row_index]
        step = scales[row_index, None]
        gate = (torch.matmul(inputs.to(torch.int32), weights["gate"][expert].to(torch.int32).t()).float()
                * step * weights["gate_scales"][expert])
        up = (torch.matmul(inputs.to(torch.int32), weights["up"][expert].to(torch.int32).t()).float()
              * step * weights["up_scales"][expert])
        hidden = F.silu(gate) * up
        down_step = hidden.abs().amax(-1, keepdim=True) / 127
        down_step = torch.where(down_step == 0, torch.ones_like(down_step), down_step)
        quantized = (hidden / down_step).round().clamp(-127, 127).to(torch.int8)
        down = (torch.matmul(quantized.to(torch.int32), weights["down"][expert].to(torch.int32).t()).float()
                * down_step * weights["down_scales"][expert])
        weight = torch.zeros(row_index.numel(), dtype=torch.float32)
        for slot in range(expert_ids.shape[1]):
            mask = (expert_ids[row_index, slot] == expert)
            weight = torch.where(mask, probabilities[row_index, slot].float(), weight)
        output.index_add_(0, row_index, weight.unsqueeze(-1) * down)
    return output, [0] * weights["gate"].shape[0]


PLE_BUDGET = 1 << 34
"""The unit's default ``qwen4exp.ple_max_bytes_per_rank`` (16 GiB)."""


def harness(*, draft: int = 0, expert_group: SimpleNamespace | None = None,
            raw: dict[str, Any] | None = None, checkpoint: bool = True,
            budget: int = PLE_BUDGET) -> SimpleNamespace:
    raw = config_dict() if raw is None else raw
    config, tensors = random_tensors(raw, seed=5) if checkpoint else (Qwen4ExpConfig.from_hf(raw), {})
    ctx_config = {
        "model.path": "",
        "model.hf_config": raw,
        "model.dtype": "bf16",
        "state.kv.dtype": "auto",
        "state.kv.page_size": PAGE,
        "sched.max_batch": 32,
        "batch.max_rows": 64,
        "spec.algorithm": "eagle" if draft else "",
        "spec.num_draft_tokens": draft,
        "qwen4exp.backend": "auto",
        "qwen4exp.prefill_backend": "",
        "qwen4exp.decode_backend": "",
        "qwen4exp.qsa_native": False,
        "qwen4exp.qsa_batch_kernel": False,
        "qwen4exp.expert_parallel": expert_group is not None,
        "hc.cloud_mix": False,
        "hc.cloud_combine": False,
    }
    ctx = CatalogUnitContext(ctx_config)
    OpsUnit(ctx, {})
    HcUnit(ctx, ctx_config)
    # The routed-expert definition the model calls; registered here as a documented test double.
    from core.contracts.kernels import Definition, Implementation, Solution

    name = "moe.w8a8_experts@1"
    ctx.services["kernels.catalog@1"].register(Definition(name, "test double", "test.w8a8_experts"))
    ctx.services["kernels.catalog@1"].register(
        Implementation(Solution("test.w8a8_experts", name, __name__ + ":_w8a8_experts"), _w8a8_experts))
    weights = WeightStore(tensors)
    holder = Holder()
    ctx.services.update({
        "state.weights@1": weights,
        "state.holder@1": holder,
        "state.kv.paged@1": PagedStore("kv.paged"),
        "state.gdn.slots@1": SlotStore("gdn.slots"),
        "layers.gdn@1": Gdn(config.text),
        "layers.linear@1": Linear(),
        "layers.embedding@1": Embedding(),
        "layers.norm@1": Norm(),
        "hc.output_logits@1": output_logits,
        "comm.group@1": expert_group,
    })
    ple_store = PleSlots(ctx.platform, holder)
    ctx.services["state.qwen4exp.ple@1"] = ple_store
    LayerUnit(ctx, ctx_config)
    services = dict(ctx.services)
    model = Qwen4ExpModel(config, "bf16", PAGE, services, draft_tokens=draft,
                          lanes=2 if draft else 0, ple_budget_bytes=budget)

    def start() -> None:
        """What ``models.qwen4exp.unit`` does: register the loader, then start the model."""
        ctx.register("state.weights@1", model.load_weights)
        model.start()

    return SimpleNamespace(model=model, config=config, ctx=ctx, weights=weights, holder=holder,
                           ple=ple_store, services=services, raw=raw, checkpoint=tensors,
                           start=start)


def test_states_page_geometry_and_verify_width():
    config = Qwen4ExpConfig.from_hf(config_dict())
    plain = states(config, "bf16", PAGE)
    assert {decl.kind for decl in plain} == {"kv.paged", "gdn.slots", "qwen4exp.ple"}
    ple = next(decl for decl in plain if decl.kind == "qwen4exp.ple")
    assert ple.lifetime == "slot" and ple.checkpoint_mode == "snapshot"
    assert ple.tensors["conv"][0] == (config.text.residual_width, (config.text.ple_conv - 1) * config.text.ngram)
    assert ple.tensors["context"] == ((config.text.ngram - 1,), "i64")
    drafting = states(config, "bf16", PAGE, draft_tokens=DRAFT)
    assert any(decl.kind == "kv.paged" and decl.layer == config.text.layers for decl in drafting)
    assert next(decl for decl in drafting if decl.kind == "qwen4exp.ple").tensors["conv"][0][1] == \
        (config.text.ple_conv - 1) * config.text.ngram + DRAFT
    with pytest.raises(ValueError):
        states(config, "bf16", 10)


def test_qsa_batch_shape_comes_from_the_worker_configuration():
    backend = harness().services["layers.qwen4exp@1"]
    # batch.max_rows=64 is only the persistent table width; scheduler plans cap at 32.
    assert (backend.qsa.page_size, backend.qsa.batch, backend.qsa.bf16) == (PAGE, 32, True)


def test_assembly_declares_every_layer_and_the_mtp_weights():
    h = harness()
    model = h.model
    assert model.assembly.layers == ["layers.qwen4exp@1"] * h.config.text.layers
    names = {decl.name for decl in model.assembly.weights}
    assert "model.language_model.embed_tokens.weight" in names and "lm_head.weight" in names
    assert "mtp.fc_hidden.weight" not in names
    # The ngram table is host memory: no shard is a device weight.
    assert not any(".ple_embedding.ngram_embedding.shard_" in name for name in names)
    assert any(".ple.key_proj.weight" in name for name in names)
    assert model.ple_host is not None
    assert model.ple_host.bytes() == (h.config.text.ngram_parts * h.config.text.ple_shard_rows *
                                      h.config.text.ple_head_width * 2)
    assert model.ple_device_bytes() == 0
    assert model.ple_step_bytes(3) == 3 * h.config.text.ple_heads * h.config.text.ple_head_width * 2
    assert not any(name.startswith("model.visual.") for name in names)
    bank = next(decl for decl in model.assembly.weights
                if decl.name == "model.language_model.layers.0.mlp.experts.gate_up")
    assert bank.shape == (h.config.text.experts, 2 * h.config.text.expert_inner, h.config.text.hidden)
    assert bank.format == "i8"
    assert model.backends == {"layers.qwen4exp@1": h.services["layers.qwen4exp@1"]}
    assert set(model.stores) == {"kv.paged", "gdn.slots", "qwen4exp.ple"}


def test_start_loads_every_declared_tensor_through_the_mapper():
    h = harness()
    h.start()
    assert h.weights.loaders, "load_weights was not registered"
    bank = h.weights.tensors["model.language_model.layers.0.mlp.experts.gate_up"]
    assert bank.dtype is torch.int8
    # Gate and up are two halves of the same expert bank; packing them came from the checkpoint.
    source = h.checkpoint["model.language_model.layers.0.mlp.experts.1.gate_proj.weight"]
    assert torch.equal(bank[1, : h.config.text.expert_inner], source)
    gdn = h.weights.tensors["model.language_model.layers.0.linear_attn.in_proj_qkvz.weight"]
    assert gdn.dtype is torch.bfloat16
    # The ngram shards went to the host table, not into a device tensor.
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    assert name not in h.weights.tensors
    assert name in h.model.ple_host.shards
    assert h.model.ple_host.shards[name].shape == (8, h.config.text.ple_head_width)
    assert h.ple.capacity() == 4


def test_ple_host_gather_reads_the_checkpoint_rows():
    h = harness()
    h.start()
    table = h.model.ple_host
    rows, width, parts = table.rows, table.width, len(table.order)
    heads = h.config.text.ple_heads
    # Give every row a value that says which row it is, then gather ids that cross shards.
    for index, name in enumerate(table.order):
        shard = table.shards[name]
        index_in_shard = torch.arange(rows, dtype=torch.float32).unsqueeze(-1)
        shard.copy_((index * rows + index_in_shard).expand(rows, width).to(shard.dtype))
    ids = torch.tensor([[0, rows, parts * rows - 1, 1],
                        [2 * rows - 1, 2 * rows, 3, rows]], dtype=torch.long)
    assert ids.shape == (2, heads)
    gathered = table.gather(ids)
    assert gathered.shape == (2, heads * width)
    # Independent oracle: per token, per head, the row of the shard that id names.
    expected = []
    for token in range(ids.shape[0]):
        row = []
        for head in range(heads):
            name = table.order[int(ids[token, head]) // rows]
            row.append(table.shards[name][int(ids[token, head]) % rows])
        expected.append(torch.cat(row))
    torch.testing.assert_close(gathered.float(), torch.stack(expected).float(), atol=1e-3, rtol=0)


def test_layer_subset_without_the_ple_layer_declares_no_table():
    raw = config_dict()
    raw["text_config"].update(num_hidden_layers=1, layer_types=["linear_attention"], ple_layer_ids=[])
    h = harness(raw=raw)
    model = h.model
    assert model.ple_host is None and model.ple_host_bytes() == 0
    assert not any(".ple." in decl.name for decl in model.assembly.weights)
    assert "qwen4exp.ple" not in {decl.kind for decl in model.assembly.states}
    h.start()
    assert h.weights.loaders


def _plan(rows, counts, starts, *, phase="prefill", draft=0):
    return SimpleNamespace(
        rows=Column.of("i32", rows), num_tokens=Column.of("i32", counts), positions=Column.of("i32", starts),
        phase=phase, draft_tokens=draft, bucket=0,
    )


def _batch(rows: int, tokens: dict[int, list[int]], *, ple: bool = True) -> Any:
    table = torch.zeros(rows + 1, PAGE * 4, dtype=torch.int32)
    for request, ids in tokens.items():
        count = len(ids)
        table[request + 1, :count] = torch.arange((request + 1) * PAGE, (request + 1) * PAGE + count) + 1
    tensors = {"req_to_token": table}
    if ple:
        mapping = torch.zeros(rows + 1, dtype=torch.int32)
        for request in tokens:
            mapping[request + 1] = request + 1
        tensors["slots.qwen4exp.ple"] = mapping

    class Batch:
        binding = Binding(0, tensors)

        @staticmethod
        def track(kind: str):
            return [], [], []

    return Batch()


def test_a_ple_free_layer_subset_serves_requests_without_ple_slots():
    """``serve --layers 1`` keeps no PLE layer: the batch has no 'slots.qwen4exp.ple' mapping,
    the PLE layer must skip instead of reading it, and the request must still run."""
    raw = config_dict()
    raw["text_config"]["ple_layer_ids"] = []
    h = harness(raw=raw)
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    assert not any(decl.kind == "qwen4exp.ple" for decl in h.model.assembly.states)
    batch = _batch(1, {0: [10, 11]}, ple=False)
    plan = _plan([0], [2], [0], phase="prefill")
    backend.prepare(batch, plan, SimpleNamespace(phase="prefill", bucket=0))
    logits, hidden = h.model.forward_hidden(torch.tensor([10, 11]), torch.tensor([0, 1]),
                                            torch.tensor([1]))
    assert logits.shape == (1, h.config.text.vocab) and torch.isfinite(logits).all()
    assert hidden.shape == (2, h.config.text.residual_width)


def test_a_config_that_declares_ple_layers_fails_closed_without_the_slot_mapping():
    h = harness()
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    with pytest.raises(RuntimeError, match="no 'slots.qwen4exp.ple'"):
        backend.prepare(_batch(1, {0: [10]}, ple=False), _plan([0], [1], [0], phase="decode"),
                        SimpleNamespace(phase="decode", bucket=0))


def test_target_forward_runs_prefill_and_decode_over_the_real_layer_unit():
    h = harness()
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    batch = _batch(2, {0: [10, 11, 12], 1: [20, 21]})
    plan = _plan([0, 1], [3, 2], [0, 0])
    backend.prepare(batch, plan, SimpleNamespace(phase="prefill", bucket=0))
    input_ids = torch.tensor([10, 11, 12, 20, 21])
    positions = torch.tensor([0, 1, 2, 0, 1])
    logits, hidden = h.model.forward_hidden(input_ids, positions, torch.tensor([2, 4]))
    assert logits.shape == (2, h.config.text.vocab) and logits.dtype is torch.float32
    assert hidden.shape == (5, h.config.text.residual_width)
    assert torch.isfinite(logits).all() and hidden.dtype is torch.bfloat16
    decode = _batch(1, {0: [10, 11, 12, 13]})
    backend.prepare(decode, _plan([0], [1], [3], phase="decode"), SimpleNamespace(phase="decode", bucket=0))
    step_logits, step_hidden = h.model.forward_hidden(torch.tensor([13]), torch.tensor([3]), torch.tensor([0]))
    assert step_logits.shape == (1, h.config.text.vocab) and torch.isfinite(step_logits).all()
    assert step_hidden.shape == (1, h.config.text.residual_width)
    # Decoding from the KV the prefill wrote must not reproduce the prompt's own last row.
    assert not torch.equal(step_logits, logits[:1])


def test_mtp_draft_head_runs_on_the_target_hidden_width():
    h = harness(draft=DRAFT)
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    input_ids = torch.tensor([13, 14, 15, 16])
    positions = torch.tensor([3, 4, 5, 6])
    hidden = torch.randn(DRAFT, h.config.text.residual_width, dtype=torch.bfloat16) * 0.02
    batch = _batch(1, {0: [10, 11, 12, 13, 14, 15, 16]})
    plan = _plan([0], [DRAFT], [3], phase="decode", draft=DRAFT)
    backend.prepare(batch, plan, SimpleNamespace(phase="decode", bucket=0))
    logits, pruned = h.model.draft_forward(input_ids, positions, hidden, torch.tensor([DRAFT - 1]))
    assert logits.shape == (1, h.config.text.vocab) and torch.isfinite(logits).all()
    assert pruned.shape == (1, h.config.text.residual_width)
    assert h.model.draft_layer == h.config.text.layers
    assert h.model.draft_weight_prefixes == ("mtp.",)
    assert h.model.optional_state_layers(DRAFT) == frozenset({h.config.text.layers})
    assert h.model.optional_state_layers(0) == frozenset()


def test_ple_layer_commits_the_accepted_verify_window():
    h = harness(draft=DRAFT)
    h.start()
    backend = h.services["layers.qwen4exp@1"]
    backend.resolve(h.model.assembly.states)
    batch = _batch(1, {0: [10, 11, 12, 13, 14, 15, 16]})
    plan = _plan([0], [DRAFT], [3], phase="decode", draft=DRAFT)
    backend.prepare(batch, plan, SimpleNamespace(phase="decode", bucket=0))
    weights = h.weights.bind("model.language_model.layers.1.").buffers()
    residual = torch.randn(DRAFT, h.config.text.residual_width, dtype=torch.bfloat16) * 0.05
    ids = torch.tensor([13, 14, 15, 16])
    out = backend.forward_ple(1, residual, weights, ids)
    assert out.shape == residual.shape and torch.isfinite(out).all()
    conv = h.ple.bind(1).buffers()["conv"]
    assert conv.shape[1] == h.config.text.residual_width
    backend.commit(torch.tensor([1]), torch.tensor([-1]))
    # One accepted extra token: the context is the accepted prefix, the window ends at it.
    context = h.ple.bind(1).buffers()["context"]
    assert context[1].tolist() == ids[:2].tolist()
    base = (h.config.text.ple_conv - 1) * h.config.text.ngram
    taps = torch.tensor([index * h.config.text.ngram for index in range(h.config.text.ple_conv)])
    stored = conv[1, :, :base]
    assert torch.isfinite(stored).all() and stored.shape == (h.config.text.residual_width, base)
    assert taps.max() <= base


def real_config_dict() -> dict[str, Any]:
    """The target checkpoint's text config (48 layers, 512 experts, a 20M-row ngram table).

    Copied from the frozen preflight evidence (``model-config.json``); only the numbers the
    declarations need are kept, and the vision tower is dropped.
    """
    kinds = ["full_attention" if (layer + 1) % 4 == 0 else "linear_attention" for layer in range(48)]
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": False,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "text_config": {
            "hidden_size": 2560,
            "vocab_size": 248320,
            "eos_token_id": 248044,
            "num_hidden_layers": 48,
            "layer_types": kinds,
            "full_attention_interval": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "hc_count": 4,
            "hc_lowrank": 320,
            "rms_norm_eps": 1e-6,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 20000000,
            "split_ngram_parts": 128,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "max_position_embeddings": 262144,
            "mamba_ssm_dtype": "float32",
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "mtp": {
                "hybrid": True,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rope_theta": 10000000,
                "mtp_use_hidden_state_from_layer": None,
            },
        },
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 2560,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [],
        },
    }


def test_the_real_config_derives_the_checkpoints_ple_layout():
    config = Qwen4ExpConfig.from_hf(real_config_dict())
    text = config.text
    assert text.ple_heads == 16 and text.ple_head_width == 160
    # The checkpoint has 128 shards of 2500012 rows; the layout follows from the config alone.
    assert (text.ngram_parts, text.ple_shard_rows) == (128, 2500012)
    assert text.residual_width == 10240 and text.q_projection_width == 12288
    assert (text.kv_projection_width, text.indexer_projection_width) == (512, 640)


def test_the_real_ple_table_is_host_memory_and_budgeted():
    raw = real_config_dict()
    # 128 shards * 2500012 rows * 160 columns * 2 B, the table the checkpoint actually holds.
    config = Qwen4ExpConfig.from_hf(raw)
    table = config.text.ngram_parts * config.text.ple_shard_rows * config.text.ple_head_width * 2
    assert table == 102400491520
    assert table / 2**30 == pytest.approx(95.37, abs=0.01)
    with pytest.raises(ValueError, match="host memory"):
        harness(raw=raw, checkpoint=False, budget=PLE_BUDGET)
    host = harness(raw=raw, checkpoint=False, budget=1 << 38)
    assert host.model.ple_host_bytes() == table
    assert host.model.ple_device_bytes() == 0
    costs = host.model.ple_step_bytes(32)
    assert costs == 32 * 16 * 160 * 2 == 163840


def test_expert_parallel_shards_banks_and_ignores_other_ranks_tensors():
    group = SimpleNamespace(size=2, rank=1, reduce=lambda tensor: tensor)
    h = harness(expert_group=group)
    model = h.model
    assert (model.expert_start, model.expert_end) == (2, 4)
    bank = next(decl for decl in model.assembly.weights
                if decl.name == "model.language_model.layers.0.mlp.experts.gate_up")
    assert bank.shape[0] == 2
    assert not model.wants_weight("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
    assert model.wants_weight("model.language_model.layers.0.mlp.experts.2.gate_proj.weight")
    assert model.wants_weight("model.language_model.layers.0.mlp.experts.3.down_proj.weight_scale")
    h.start()
    assert h.weights.tensors["model.language_model.layers.0.mlp.experts.down"].shape[0] == 2


def test_nonzero_quantized_offset_fails_closed():
    h = harness()
    checkpoint = dict(h.checkpoint)
    name = "model.language_model.layers.3.self_attn.q_proj.weight_offset"
    checkpoint[name] = torch.ones_like(checkpoint[name])
    h.weights.checkpoint = checkpoint
    with pytest.raises(ValueError, match="zero symmetric"):
        h.start()
