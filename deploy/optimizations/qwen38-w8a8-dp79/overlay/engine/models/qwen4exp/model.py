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



def _tp4_gdn_weights(w, rank):
    # Checkpoint mapper still validates and loads full weights. Materialize once
    # per generation. GDN verification graph capture must not allocate weights.
    if rank not in range(4):
        raise ValueError(f"invalid GDN TP4 rank {rank}")
    p = "linear_attn."
    local = dict(w)
    def split(name, widths):
        key = p + name
        parts = w[key].split(widths, dim=0)
        local[key] = torch.cat([part.chunk(4, dim=0)[rank] for part in parts], dim=0)
    split("in_proj_qkvz.weight", (2048, 2048, 6144, 6144))
    split("in_proj_ba.weight", (48, 48))
    split("conv1d.weight", (2048, 2048, 6144))
    for suffix in ("dt_bias", "A_log"):
        local[p + suffix] = w[p + suffix].chunk(4)[rank]

    return local

def states(cfg: Qwen4ExpConfig, dtype: str, page_size: int, *, draft_tokens: int = 0,
           kv_dtype: str | None = None, conv_dtype: str | None = None, ssm_dtype: str = "f32") -> list[StateDecl]:
    text = cfg.text
    assert_ple_layer_subset(text)
    if page_size < 4 or page_size % text.indexer_compress:
        raise ValueError("QSA pages must contain a whole number of four-token groups")
    out: list[StateDecl] = []
    kv = ((page_size, 1, text.head_dim), kv_dtype or dtype)
    raw = ((page_size, text.indexer_dim), kv_dtype or dtype)
    compressed = ((page_size // text.indexer_compress, text.indexer_dim), kv_dtype or dtype)
    for layer, kind in enumerate(text.layer_types):
        if kind == "full_attention":
            out.append(StateDecl("kv.paged", layer, {"k": kv, "v": kv, "index_raw": raw,
                                                       "index_compressed": compressed}, "request", tokens_per_item=page_size))
        else:
            if (text.linear_key_heads, text.linear_value_heads, text.linear_key_dim, text.linear_value_dim) != (16, 48, 128, 128):
                raise ValueError("GDN TP4 requires 16 key heads and 48 value heads of width 128")
            temporal = (text.linear_value_heads // 4, text.linear_value_dim, text.linear_key_dim)
            out.append(StateDecl("gdn.slots", layer, {
                "conv": ((text.gdn_qkv_width // 4, text.linear_conv - 1), conv_dtype or dtype),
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
        import torch.distributed as dist
        self.tp_rank = self.expert_group.rank % 4
        assert self.expert_group.size % 4 == 0
        for first in range(0, self.expert_group.size, 4):
            g = dist.new_group(list(range(first,first+4)),backend="hccl")
            if first <= self.expert_group.rank < first+4:
                self.tp_group = g
        check = torch.tensor([self.expert_group.rank],device="npu",dtype=torch.float32)
        check = self.tp_sum(check)
        assert check.item() == 16*(self.expert_group.rank//4)+6
        print("TP4_READY",self.expert_group.rank,self.tp_rank,check.item(),flush=True)
        self.layer.qsa.configure_tp4(self.tp_rank, self.tp_concat)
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
        # This TP4 MTP layer only consumes QSA metadata. Leave the complete
        # target backend registered for verify, prefill, and recurrent commit.
        self.draft_backends = (self.layer.qsa,) if draft_tokens == 4 else ("layers.qwen4exp@1",)
        if draft_tokens == 4:
            print("MTP_QSA_ONLY", flush=True)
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

    def tp_concat(self, local):
        import torch.distributed as dist
        out = local.new_empty((4*local.shape[0],local.shape[1]))
        dist.all_gather_into_tensor(out,local.contiguous(),group=self.tp_group)
        return out.view(4,local.shape[0],-1).transpose(0,1).reshape(local.shape[0],-1)

    def tp_sum(self, tensor):
        import torch.distributed as dist
        buf=tensor.float().contiguous().clone()
        dist.all_reduce(buf, group=self.tp_group)
        return buf.to(tensor.dtype)

    def start(self) -> None:
        a = self._assembly
        self.weights.declare(a.weights)
        allocated = self.weights.bind("").buffers().values()
        # Budget the additional contiguous per-rank copies retained by _all_weights.
        extra = sum(w.numel() * w.element_size() // 4 for k, w in self.weights.bind("").buffers().items()
                    if k.endswith(tuple(".linear_attn." + name for name in
                                        ("in_proj_qkvz.weight", "in_proj_ba.weight", "conv1d.weight", "out_proj.weight"))))
        # Persistent copies captured for each local verification MoE graph.
        extra += sum(w.numel() * 4 for k, w in self.weights.bind("").buffers().items()
                     if k.endswith((".mlp.experts.gate_scales", ".mlp.experts.up_scales"))
                     or (True and k.endswith(".mlp.gate.weight") and w.dtype != torch.float32))
        # Budget NZ copies, transpose staging and communicator. Keep ND for prefill.
        extra += self.text.layers*64*(2560*1280+640*2560)+(640<<20)
        print("MC16_BUDGET",self.text.layers*64*(2560*1280+640*2560)+(640<<20),flush=True)
        extra += self.text.layers*2*10240*320*2  # HC52 BF16 UP, original ND retained
        extra += 2 << 20  # GX68 gate constants and graph outputs
        extra += 6 << 20  # DP53 FP32 router plus staging
        extra += 16 << 20  # QSA27 capture outputs and HC buffers
        extra += 304 << 20  # FULL23 QKV weights, rotary table, private rings and staging
        extra+=self.text.layer_types.count("linear_attention")*(4*2560*2+5*6*2560*2+30720*8+24)
        extra+=self.text.layer_types.count("linear_attention")*(2560*3*8+6*2560*2+20*(196608+256)*2)
        self.holder.size(a.states, extra + sum(t.numel() * t.element_size() for t in allocated) + self.scratch_bytes())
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
        """Bytes a step's gathered rows occupy: tokens 脳 every ngram head's row, one transfer."""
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
            views = [v.buffers() for v in self._views]
            for i, kind in enumerate(self.text.layer_types):
                if kind == "linear_attention":
                    views[i] = _tp4_gdn_weights(views[i], self.tp_rank)
            self._cached = (generation, views)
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
        return core.reshape(block.shape[0], -1)

    def _mc2_pack(self,w,const):
        import torch.distributed as dist
        import torch_npu
        if not hasattr(self,"_mc2_pg"):
            assert self.expert_group.size==8
            self._mc2_pg=dist.new_group(list(range(8)),backend="hccl")
            self._mc2_name=self._mc2_pg._get_backend(torch.device("npu")).get_hccl_comm_name(self.expert_group.rank)
        def nz(key):
            prev=getattr(torch.npu.config,"allow_internal_format",False)
            try:
                torch.npu.config.allow_internal_format=True
                data=torch_npu.npu_format_cast(w["mlp.experts."+key].transpose(1,2).contiguous(),29)
            finally:
                torch.npu.config.allow_internal_format=prev
            if torch_npu.get_npu_format(data)!=29:raise RuntimeError("NZ format not available")
            return [data]
        const["w1"]=nz("gate_up")
        const["w2"]=nz("down")
        const["mask"]=torch.full((1,),self.expert_group.rank<4,device="npu",dtype=torch.bool)
        const["down_scale"]=w["mlp.experts.down_scales"].float().contiguous()

    def _mc2_serve(self,x,w,const):
        import torch.distributed as dist
        from cloud_ops_turbo import cloud_moe_fusion
        assert x.dtype==torch.bfloat16 and x.shape==(4,2560)
        r=self.tp_rank
        ids,probs=self.catalog.call("qwen4exp.route@1",{"hidden":self.text.hidden,"experts":self.text.experts},
            x.float(),const["_router"],self.text.top_k,self.text.norm_topk_prob)
        v=x[r:r+1].contiguous()
        out=torch.empty_like(v)
        counts=torch.empty(64,dtype=torch.int32,device=v.device)
        cloud_moe_fusion(v,const["w1"],const["w2"],ids[r:r+1].int().contiguous(),
            [const["gate_up_scales"]],[const["down_scale"]],probs[r:r+1].float().contiguous(),
            self._mc2_name,80,8,out,counts,const["mask"],0.)
        shared=self.catalog.call("qwen4exp.shared_float@1",{"hidden":self.text.hidden},x.float(),
            w["mlp.shared_expert.gate_proj.weight"],w["mlp.shared_expert.up_proj.weight"],
            w["mlp.shared_expert.down_proj.weight"],w["mlp.shared_expert_gate.weight"])
        full=torch.empty((8,2560),dtype=out.dtype,device=out.device)
        dist.all_gather_into_tensor(full,out,group=self.expert_group.device_group)
        return full[:4],shared,counts,ids,probs

    def _gm96_mask(self,c):
        import torch.distributed as dist
        rank=self.expert_group.rank
        if (rank not in range(8) or self.expert_group.size!=8 or self.tp_rank!=rank%4
                or dist.get_world_size(self.tp_group)!=4 or dist.get_rank(self.tp_group)!=self.tp_rank
                or self.text.top_k!=10 or self.text.experts!=512 or self.draft_tokens!=4
                or c["mask"].shape!=(1,) or c["mask"].dtype!=torch.bool):
            raise RuntimeError("GM96 requires ordered EP8, TP4, single-row D4 and 80 routes")
        c["mask96"]=torch.ones_like(c["mask"])

    def _gm96_proof(self,raw,counts,ids,routed):
        import torch.distributed as dist
        # Audit the complete replica, including raw results on the formerly
        # inactive ranks, and all 512 expert counts before the original oracle.
        group=self.expert_group.device_group
        every=raw.new_empty((8,2560))
        tally=counts.new_empty((512,))
        dist.all_gather_into_tensor(every,raw.contiguous(),group=group)
        dist.all_gather_into_tensor(tally,counts.contiguous(),group=group)
        keys=ids.cpu().long().flatten()
        if (keys.numel()!=40 or int(keys.min())<0 or int(keys.max())>=512
                or counts.dtype!=torch.int32 or counts.shape!=(64,)):
            return False
        expected=torch.bincount(keys,minlength=512)*2
        return (torch.equal(every[:4],routed) and torch.equal(every[4:],routed)
                and bool(torch.isfinite(every).all()) and int(expected.sum())==80
                and torch.equal(tally.cpu().long(),expected))


    def _serve48(self,x,w,const,out,g96):
        import torch.distributed as dist
        from cloud_ops_turbo import cloud_moe_fusion
        if (x.dtype!=torch.bfloat16 or x.shape!=(4,2560) or out.shape!=(1,2560)
                or const["_router"].dtype!=torch.float32 or const["_router"].shape!=(512,2560)
                or out.dtype!=x.dtype or out.device!=x.device or not out.is_contiguous()):
            raise RuntimeError("GR48 invalid activation or output")
        r=self.tp_rank
        v=x[r:r+1].contiguous()
        f=x.float()
        from .hc38 import join79
        current=torch.npu.current_stream()
        side=self._shared19_stream
        side.wait_stream(current)
        # Start the original scalar GEMM + sigmoid while the router is
        # busy. Keep the other three independent FP32 GEMMs unchanged.
        with torch.npu.stream(side):
            fv=f[r:r+1]
            scale=torch.nn.functional.linear(fv,w["mlp.shared_expert_gate.weight"]).sigmoid()
            gate=torch.nn.functional.linear(fv,w["mlp.shared_expert.gate_proj.weight"])
            activated=torch.nn.functional.silu(gate)
            up=torch.nn.functional.linear(fv,w["mlp.shared_expert.up_proj.weight"])
            down=torch.nn.functional.linear(activated*up,w["mlp.shared_expert.down_proj.weight"])
        logits=torch.nn.functional.linear(f,const["_router"])
        probs,ids=logits.softmax(-1).topk(self.text.top_k,dim=-1)
        if self.text.norm_topk_prob:
            probs=probs/probs.sum(-1,keepdim=True)
        counts=torch.empty(64,dtype=torch.int32,device=v.device)
        cloud_moe_fusion(v,const["w1"],const["w2"],ids[r:r+1].int().contiguous(),
            [const["gate_up_scales"]],[const["down_scale"]],probs[r:r+1].float().contiguous(),
            self._mc2_name,80,8,out,counts,None,0.)
        current.wait_stream(side)
        # This wait snapshots the end of the shared GEMM. The independent
        # gate reuses that stream while merge + TP4 gather run on main.
        try:
            with torch.npu.stream(side):
                gate96=(2*(g96.float()/4).sigmoid()).contiguous()
            row,shared=join79(down,scale,out,r)
            full=row.new_empty((4,2560))
            dist.all_gather_into_tensor(full,row,group=self.tp_group)
        finally:
            current.wait_stream(side)
        return full,shared,counts,ids,probs,out,gate96

    def _shared19_serve(self,x,w,const):
        import torch.distributed as dist
        from cloud_ops_turbo import cloud_moe_fusion
        assert x.dtype==torch.bfloat16 and x.shape==(4,2560)
        r=self.tp_rank
        v=x[r:r+1].contiguous()
        current=torch.npu.current_stream()
        side=self._shared19_stream
        side.wait_stream(current)
        with torch.npu.stream(side):
            shared=self.catalog.call("qwen4exp.shared_float@1",{"hidden":self.text.hidden},v.float(),
                w["mlp.shared_expert.gate_proj.weight"],w["mlp.shared_expert.up_proj.weight"],
                w["mlp.shared_expert.down_proj.weight"],w["mlp.shared_expert_gate.weight"])
        # Router shape and inputs identical to MC16. No duplicate dispatch.
        ids,probs=self.catalog.call("qwen4exp.route@1",{"hidden":self.text.hidden,"experts":self.text.experts},
            x.float(),const["_router"],self.text.top_k,self.text.norm_topk_prob)
        out=torch.zeros_like(v)
        counts=torch.empty(64,dtype=torch.int32,device=v.device)
        cloud_moe_fusion(v,const["w1"],const["w2"],ids[r:r+1].int().contiguous(),
            [const["gate_up_scales"]],[const["down_scale"]],probs[r:r+1].float().contiguous(),
            self._mc2_name,80,8,out,counts,const["mask"],0.)
        current.wait_stream(side)
        row=(out.float()+shared).to(x.dtype)
        full=row.new_empty((8,2560))
        dist.all_gather_into_tensor(full,row,group=self.expert_group.device_group)
        # Active sources 0..3 own the four merged tokens. Upper replica is masked.
        return full[:4],shared,counts,ids,probs,out

    def _full75(self,x,const,ids,probs,raw,counts):
        # Audit the original DP65 all-active operation on validated reference
        # routing data. Never feed a corrupted graph ID to an expert kernel.
        from cloud_ops_turbo import cloud_moe_fusion
        r=self.tp_rank
        v=x[r:r+1].contiguous()
        expected=torch.zeros_like(v)
        tally=torch.empty(64,dtype=torch.int32,device=v.device)
        mask=const["mask96"]
        cloud_moe_fusion(v,const["w1"],const["w2"],ids[r:r+1].int().contiguous(),
            [const["gate_up_scales"]],[const["down_scale"]],probs[r:r+1].float().contiguous(),
            self._mc2_name,80,8,expected,tally,mask,0.)
        return (bool(mask.all()) and raw.shape==expected.shape and raw.dtype==expected.dtype
                and counts.dtype==tally.dtype and counts.shape==tally.shape
                and bool(torch.isfinite(expected).all()) and torch.equal(expected,raw)
                and torch.equal(tally,counts))

    def _shared19_check(self,layer,step,w,outputs,*,fallback31=False,dual96=False):
        import json
        import torch.distributed as dist
        x,_,_,merged,local,counts,ids,probs,raw=outputs
        routed,shared,c0,i0,p0=self._mc2_serve(x,w,self._moe_static[layer,"joint"])
        def gather(t):
            result=t.new_empty((8,2560))
            dist.all_gather_into_tensor(result,t.contiguous(),group=self.expert_group.device_group)
            return result
        all_shared=gather(local)
        all_raw=gather(raw)[:4]
        pairs=((all_raw,routed),(counts,c0*2 if dual96 else c0),(ids,i0),(probs,p0),
               (all_shared[:4],all_shared[4:]),(merged,(routed.float()+all_shared[:4]).bfloat16()))
        bad=sum(1<<k for k,(a,b) in enumerate(pairs)
                if a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a,b))
        if dual96 and not self._full75(x,self._moe_static[layer,"joint"],i0,p0,raw,counts):
            bad|=1<<13
        if dual96 and not self._gm96_proof(raw,counts,ids,routed):
            bad|=1<<12
        flag=torch.tensor([bad],device=x.device,dtype=torch.int32)
        dist.all_reduce(flag,op=dist.ReduceOp.MAX,group=self.expert_group.device_group)
        if int(flag.item()):
            raise RuntimeError(f"SHARED19 route, count, replica or merge mismatch {layer}/{step} local={bad}")
        # Keep the original MC16 statistics on the four-row reference path.
        self._mc16_check(layer,step,w,(*outputs[:3],all_raw,shared,c0 if dual96 else counts,ids,probs),fallback31=fallback31)
        if dual96:print("DP75_MATCH",self.expert_group.rank,layer,step,flush=True)
        def compare(a,b):
            a,b=a.float().cpu(),b.float().cpu()
            d=(a-b).abs()
            if not torch.isfinite(d).all():
                raise RuntimeError("SHARED19 nonfinite")
            return dict(n=int((d!=0).sum()),total=d.numel(),maximum=float(d.max()),
                        rel=float(d.norm()/b.norm().clamp_min(1e-12)))
        stats=dict(rank=self.expert_group.rank,layer=layer,step=step,
                   shared=compare(all_shared[:4],shared),
                   endpoint=compare(merged,(routed.float()+shared).bfloat16()))
        print("Q31_FALLBACK_SHARED" if fallback31 else "SHARED19_CHECK",json.dumps(stats,separators=(",",":")),flush=True)
        if max(stats["shared"]["rel"],stats["endpoint"]["rel"])>=.02:
            raise RuntimeError("SHARED19 divergent single-row branch")
        return stats


    def _mc16_revised(self,block,w,c,ids,p):
        import torch_npu
        # Separate, uncaptured oracle. Use native input quantization directly on BF16.
        tokens,scales = torch_npu.npu_dynamic_quant(block)
        scales = scales.flatten().float()
        n,width = ids.shape
        local = ids-self.expert_start
        local = torch.where((local>=0)&(local<64),local,-1)
        sorted_ids,order = local.float().flatten().sort(stable=True)
        assigned = sorted_ids.clamp_min(0).long()
        rows = order//width
        ends = (assigned[:,None]<=c["_expert_no"]).sum(0)
        def project(x,key):
            return torch_npu.npu_grouped_matmul(
                [x],[w["mlp.experts."+key].transpose(1,2)],group_list=ends,
                split_item=3,group_type=0,output_dtype=torch.int32)[0].float()
        pair = project(tokens.index_select(0,rows),"gate_up")
        gate,up = (pair * scales.index_select(0,rows)[:,None]
                   * c["gate_up_scales"].index_select(0,assigned)).chunk(2,dim=1)
        hidden = torch.nn.functional.silu(gate)*up
        scale = hidden.abs().amax(dim=1,keepdim=True)/127
        scale = torch.where(scale==0,1.0,scale)
        q = (hidden/scale).half().float().round().clamp(-127,127).to(torch.int8)
        down = project(q,"down") * scale * c["down_scale"].index_select(0,assigned)
        # Restore exact router order. Only one rank owns each (token, route).
        # Gather unweighted units before adding so EP grouping cannot reorder the sum.
        units = torch.where((sorted_ids>=0)[:,None],down.bfloat16().float(),0.)
        units = units.index_select(0,order.float().argsort()).view(n,width,-1)
        units = self.expert_group.reduce(units)
        acc = torch.zeros_like(block,dtype=torch.float32)
        for j in range(width):
            acc += units[:,j]*p[:,j:j+1].float()
        return acc.bfloat16()

    def _mc16_check(self,layer,step,w,outputs,*,fallback31=False):
        import json
        import torch.distributed as dist
        block,_,_,actual,shared,counts,ids,p=outputs
        c=self._moe_static[layer,"joint"]
        if ids.shape!=p.shape or ids.shape!=(4,10) or actual.dtype!=torch.bfloat16:
            raise RuntimeError("MC16 signature")
        for t in (block,ids.int(),p.float()):
            every=t.new_empty((8*t.shape[0],*t.shape[1:]))
            dist.all_gather_into_tensor(every,t.contiguous(),group=self.expert_group.device_group)
            every=every.view(8,*t.shape)
            if not torch.equal(every,every[:1].expand_as(every)):
                raise RuntimeError("MC16 input mismatch between ranks")
        expected=torch.bincount(ids.cpu().long().flatten(),minlength=512)
        start=self.expert_start
        if not torch.equal(counts.cpu().long(),expected[start:start+64]):
            raise RuntimeError("MC16 expert counts")
        base={k:c[k] for k in ("_active","_expert_no","gate_up_scales","_router")}
        original,shared_ref=self.layer.moe.forward(block,w,group=self.expert_group,
                         expert_start=start,local_only=True,static=base)
        original=self.expert_group.reduce(original.float())
        revised=self._mc16_revised(block,w,c,ids,p)
        if not torch.equal(shared,shared_ref):
            raise RuntimeError("MC16 shared expert mismatch")
        # Compute metrics on CPU only after completing the same collective sequence.
        actual,original,revised,shared=[v.cpu() for v in (actual,original,revised,shared)]
        def diff(a,b):
            d=(a.float()-b.float()).abs()
            if a.shape!=b.shape or not torch.isfinite(d).all():
                raise RuntimeError("MC16 invalid probe")
            bad=d.nonzero()
            return dict(n=len(bad),total=d.numel(),first=bad[0].tolist() if len(bad) else None,
                        maximum=float(d.max()),rel=float(d.norm()/b.float().norm().clamp_min(1e-12)))
        def endpoint(y):
            return (y.float()+shared).bfloat16()
        rounded=original.bfloat16()
        record=dict(rank=self.expert_group.rank,layer=layer,step=step,
                    routed_vs_original=diff(actual,original),
                    routed_vs_original_bf16=diff(actual,rounded),
                    routed_vs_revised=diff(actual,revised),
                    revised_vs_original_bf16=diff(revised,rounded),
                    endpoint_vs_original=diff(endpoint(actual),endpoint(original)),
                    endpoint_vs_revised=diff(endpoint(actual),endpoint(revised)),
                    endpoint_round_only=diff(endpoint(rounded),endpoint(original)))
        print("Q31_FALLBACK_MC16" if fallback31 else "MC16_CHECK",json.dumps(record,separators=(",",":")),flush=True)
        if record["endpoint_vs_original"]["rel"]>=.02:
            raise RuntimeError(f"MC16 divergence at {layer}/{step}")
        return record


    def _get27_static(self,layer,x,w):
        key=(layer,'joint')
        if key not in self._moe_static:
            c=self.layer.moe.static(x,w,cache_router=True)
            self._mc2_pack(w,c)
            self._moe_static[key]=c
        return self._moe_static[key]

    def _joint_mlp(self, layer, x, attn, injection, w):
        from cloud_ops_turbo import cloud_combine_mix
        key=(layer,"joint")
        prefix="mlp_hyper_connection."
        linear=self.text.layer_types[layer]=="linear_attention"
        inputs=x,attn,injection
        def eager(args,bank,static=None):
            x,a,g=args
            if linear:
                a=self.linear.forward(a,w["linear_attn.out_proj.weight"])
            block,before,gate=cloud_combine_mix(x,w[prefix+"hc_norm.weight"],w[prefix+"input_mix_weight_up.weight"],a,g,None,bank,True,self.text.hc_streams,self.text.eps)
            return block,before,gate,*self._shared19_serve(block,w,static)
        if key not in self._hc_sites:
            bank=torch.cat((w[prefix+"input_mix_weight_down.weight"],w[prefix+"block_inject_weight.weight"]))
            const=self._get27_static(layer,x,w)
            if not hasattr(self,"_shared19_stream"):
                self._shared19_stream=torch.npu.Stream()
                print("SHARED19_STREAM",self.expert_group.rank,flush=True)
            self._moe_static[key]=const
            if layer==0: print("MOE_STATIC_JOINT",x.shape,flush=True)
            buffers=(x,attn.contiguous().clone(),injection)
            graph=torch.npu.NPUGraph()
            stream=self._hc_stream
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                eager(buffers,bank,const)
            torch.npu.current_stream().wait_stream(stream)
            with torch.npu.graph(graph,pool=self._hc_pool,stream=stream):
                outputs=eager(buffers,bank,const)
            self._hc_sites[key]=[buffers,bank,graph,outputs,0]
        site=self._hc_sites[key]
        buffers,bank,graph,outputs,n=site
        for dst,src in zip(buffers,inputs,strict=True):
            if dst.shape!=src.shape or dst.dtype!=src.dtype: raise RuntimeError("joint input mismatch")
        if buffers[0] is not x or buffers[2] is not injection:
            raise RuntimeError("HC to joint binding changed")
        buffers[1].copy_(attn)
        graph.replay()
        if n<3 or 39<=n<42:
            ref=eager(inputs,bank,self._moe_static[key])
            # Masked sources have no specified raw output.
            limit=9 if self.expert_group.rank<4 else 8
            if not all(torch.equal(x,y) for x,y in zip(ref[:limit],outputs[:limit],strict=True)):
                raise RuntimeError(f"MC16 graph replay mismatch {layer}")
            self._shared19_check(layer,n+1,w,outputs,fallback31=not linear)
            if n==2: print("JOINT_MATCH" if linear else "Q31_FALLBACK_JOINT",layer,flush=True)
        site[-1]+=1
        return outputs[:5]

    def _hc26_init(self):
        generation = self._cached[0]
        if getattr(self, "_hc_generation", None) != generation or not hasattr(self, "_hc_sites"):
            self._hc_sites = {}
            self._moe_static = {}
            self._hc_generation = generation
            self._hc_stream = torch.npu.Stream()
            self._hc_pool = torch.npu.graph_pool_handle()
            self._hc_checks = self._gdn_calls = self._gdn_checks = 0
            self._hc_replays = 0

    def _hc_replay(self, layer, branch, tensors, w, stage27=False):
        # Only in the isolated, eager EP16 target, single stream. Keep graph I/O per site.
        generation = self._cached[0]
        if getattr(self, "_hc_generation", None) != generation or not hasattr(self, "_hc_sites"):
            self._hc_sites = {}
            self._moe_static = {}
            self._hc_generation = generation
            self._hc_stream = torch.npu.Stream()
            self._hc_pool = torch.npu.graph_pool_handle()
            self._hc_checks = self._gdn_calls = self._gdn_checks = 0
            self._hc_replays = 0
        def eager(args):
            if branch == "moe":
                return self.layer.moe.forward(args[0], w, group=self.expert_group, expert_start=self.expert_start, local_only=True)
            if branch == "attn":
                return self._mix(args[0], w, "attn")
            if branch == "mlp":
                return self._mix(self._combine(*args), w, "mlp")
            if branch=="end":
                state, total, gate, shared = args
                mlp = total  # Already merged in FP32 and rounded once before AllGather.
                return self._combine(state, mlp, gate), mlp
            return (self._combine(*args),)
        key = (layer, "end27" if stage27 else branch)
        fallback31 = not stage27 and self.text.layer_types[layer]=="full_attention"
        if key not in self._hc_sites:
            if branch in ("attn", "mlp"):
                from cloud_ops_turbo import cloud_mix, cloud_combine_mix
                prefix = branch + "_hyper_connection."
                bank = torch.cat((w[prefix+"input_mix_weight_down.weight"],w[prefix+"block_inject_weight.weight"]))
                if not hasattr(self, "_hc_banks"):
                    self._hc_banks = {}
                self._hc_banks[key] = bank
                norm = w[prefix+"hc_norm.weight"]
                up = w[prefix+"input_mix_weight_up.weight"]
                def fused(args):
                    if branch == "attn":
                        return cloud_mix(args[0],norm,up,None,bank,True,self.text.hc_streams,self.text.eps)
                    return cloud_combine_mix(args[0],norm,up,args[1],args[2],None,bank,True,self.text.hc_streams,self.text.eps)
                ref, actual = eager(tensors), fused(tensors)
                errors = []
                for a,b in zip(actual,ref,strict=True):
                    if a.shape!=b.shape or a.dtype!=b.dtype: raise RuntimeError(f"HC shape/dtype {branch} {a.shape} {b.shape} {a.dtype} {b.dtype}")
                    errors.append(float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-6)))
                print("Q31_FALLBACK_HC" if fallback31 else "FUSED_HC",layer,branch,errors,flush=True)
                if not all(e <= .02 for e in errors): raise RuntimeError(f"HC relative L2 {layer} {branch} {errors}")
                eager=fused
            if branch == "moe":
                # Originals remain available to eager() for bitwise replay checks.
                const = self.layer.moe.static(tensors[0], w, cache_router=True)
                self._moe_static[key] = const
                def prepared(args):
                    return self.layer.moe.forward(args[0], w, group=self.expert_group,
                                                  expert_start=self.expert_start,
                                                  local_only=True, static=const)
                if layer == 0:
                    print("MOE_STATIC", tensors[0].shape, True, flush=True)
            run = prepared if branch == "moe" else eager
            buffers = (tensors[0], tensors[1].contiguous().clone(), tensors[2], tensors[3]) if branch=='end' else tuple(t.contiguous().clone() for t in tensors)
            graph = torch.npu.NPUGraph()
            self._hc_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self._hc_stream):
                run(buffers)
            torch.npu.current_stream().wait_stream(self._hc_stream)
            with torch.npu.graph(graph, pool=self._hc_pool, stream=self._hc_stream):
                outputs = run(buffers)
            self._hc_sites[key] = [buffers, graph, outputs, 0]
        site31 = self._hc_sites[key]
        buffers, graph, outputs, checked31 = site31
        for buf, t in zip(buffers, tensors, strict=True):
            if t.shape != buf.shape or t.dtype != buf.dtype:
                raise RuntimeError("HC graph signature changed")
        if branch=='end' and (buffers[0] is not tensors[0] or buffers[2] is not tensors[2] or buffers[3] is not tensors[3]):
            raise RuntimeError("joint to HC binding changed")
        if branch=='end':
            buffers[1].copy_(tensors[1])
        else:
            for buf,t in zip(buffers,tensors,strict=True):
                buf.copy_(t)
        graph.replay()
        self._hc_replays += 1
        if checked31 < 4:
            if branch in ("attn","mlp") and checked31>0:
                from cloud_ops_turbo import cloud_mix, cloud_combine_mix
                bank = self._hc_banks[key]
                prefix = branch + "_hyper_connection."
                norm,up = w[prefix+"hc_norm.weight"],w[prefix+"input_mix_weight_up.weight"]
                if branch == "attn":
                    expected=cloud_mix(tensors[0],norm,up,None,bank,True,self.text.hc_streams,self.text.eps)
                else:
                    expected=cloud_combine_mix(tensors[0],norm,up,tensors[1],tensors[2],None,bank,True,self.text.hc_streams,self.text.eps)
            else:
                expected = eager(tensors)
            if not all(torch.equal(x, y) for x, y in zip(expected, outputs, strict=True)):
                raise RuntimeError(f"HC graph mismatch at {layer}/{branch}")
            site31[3]+=1
            if branch=='end' and checked31==0:
                print('Q31_FALLBACK_LINK' if fallback31 else 'HC_LINK_OK',layer,flush=True)
            self._hc_checks += 1
        return outputs


    @staticmethod
    def _g25_addr(t):
        return t.data_ptr(),t.shape,t.stride(),t.dtype,t.device

    def _g25_prepare(self,m):
        # All 36 layers consume one logical decode row. Metadata.prepare creates
        # lanes=arange(bs); only the dynamic live slot changes between calls.
        if not (m.verify and m.steps==4 and not m.graph and m.lanes is not None
                and m.lanes.shape==(1,) and m.mamba_cache_indices.shape==(1,)):
            raise RuntimeError("GDN25 requires eager single-row D4")
        self._hc26_init()
        state=self.layer.gdn.states
        current=(self._cached[0],self.catalog.version,state.generation,id(state),
                 id(self.tp_group),id(self.expert_group.device_group),self.tp_rank,
                 *(self._g25_addr(t) for t in (*state.pools()[:2],*state.verify_pools())))
        if not hasattr(self,'_g25_batch') or self._g25_batch[0][0]!=current[0]:
            if int(m.lanes.item())!=0:
                raise RuntimeError("GDN25 expected eager lane zero")
            self._g25_batch=(current,m.mamba_cache_indices.contiguous().clone(),m.lanes.contiguous().clone(),
                             m.mamba_cache_indices.new_empty((1,),dtype=torch.int64))
        key,slot,lane,safe35=self._g25_batch
        if key!=current:
            raise RuntimeError("GDN25 stale state pool, catalog or group")
        for dst,src in ((slot,m.mamba_cache_indices),(lane,m.lanes)):
            if dst.shape!=src.shape or dst.dtype!=src.dtype or dst.device!=src.device:
                raise RuntimeError("GDN25 metadata signature")
            dst.copy_(src)
        # One device slot per D4 step. All captured layers read the same stable buffer.
        safe35.copy_(slot.long().clamp_min(0))
        return slot,lane

    def _g29_addresses(self,bound,constants):
        w=bound[0]
        plan=constants[2][0]
        take,perm,tail,safe35=plan[4]
        if safe35 is not self._g25_batch[3]:
            raise RuntimeError("GDN35 stale slot buffer")
        tensors=(constants[0],constants[3],*bound[1:],plan[0],plan[1],plan[2],plan[3],take,perm,tail,safe35,*constants[2][2:],
                 w["linear_attn.conv1d.weight"],w["linear_attn.out_proj.weight"],w["linear_attn.norm.weight"],
                 *constants[4:7],w["mlp.shared_expert_gate.weight"],
                 w["mlp.shared_expert.gate_proj.weight"],w["mlp.shared_expert.up_proj.weight"],
                 w["mlp.shared_expert.down_proj.weight"],constants[1]["_router"],constants[1]["mask96"],constants[1]["mask"])
        if len(constants)==10:
            tensors=(*tensors,w["linear_attn.in_proj_ba.weight"],w["linear_attn.A_log"],
                     w["linear_attn.dt_bias"],*constants[7],*constants[8:])
        return tuple(self._g25_addr(t) for t in tensors)

    def _g25_run(self,layer,residual,w,meta):
        # Private capture site, same lifetime as the linked HC graphs.
        key=(layer,"g25")
        if key not in self._hc_sites:
            self._g25_capture(layer,residual,w,meta,key)
        site=self._hc_sites[key]
        graph,result,bound,addr,constants,token,n=site
        buf=bound[1]
        if (bound[0] is not w or bound[2] is not meta[0] or bound[3] is not meta[1]
                or buf.shape!=residual.shape or buf.device!=residual.device or buf.dtype!=residual.dtype
                or token!=(self._mc2_name,self.layer.gdn.states.generation,self._cached[0])
                or addr!=self._g29_addresses(bound,constants)):
            raise RuntimeError("GDN25 captured input or state changed")
        # A PLE layer or new step can freely change its incoming address.
        buf.copy_(residual)
        if n<3 or 39<=n<42:
            self._g25_check(layer,site)
        else:
            graph.replay()
        self._gdn_calls+=1
        site[-1]+=1
        return result[-1]

    def _g28_pack(self,w):
        proj=w["linear_attn.out_proj.weight"]
        norm=w["linear_attn.norm.weight"]
        if (self.tp_rank not in range(4) or proj.shape!=(2560,6144) or norm.shape!=(128,)
                or proj.dtype!=torch.bfloat16 or norm.dtype!=torch.bfloat16 or not norm.is_contiguous()
                or self.text.output_gate!="sigmoid"):
            raise RuntimeError("GDN28 projection signature")
        # vLLM gdn_fused_outproj.py uses 20 output tiles of 128 rows each.
        local=proj.narrow(1,1536*self.tp_rank,1536).contiguous()
        tiles=local.view(20,8,16,96,16).permute(0,3,1,2,4).contiguous()
        pack=local.new_zeros((20,196608+256))
        pack[:,:196608].copy_(tiles.view(20,196608))
        return pack

    def _g28_out(self,core,z,w,packed):
        import torch.distributed as dist
        if (core.shape!=(4,12,128) or not core.is_contiguous() or z.shape!=core.shape
                or z.stride()!=(4096,128,1) or core.dtype!=torch.bfloat16 or z.dtype!=core.dtype):
            raise RuntimeError("GDN28 core or z shape/stride")
        local=torch.ops.cloud_ops_turbo.gdn_strided_norm_outproj(
            core,z,w["linear_attn.norm.weight"],packed,0,128,4096,2,17)
        if local.shape!=(4,2560) or local.dtype!=core.dtype or not local.is_contiguous():
            raise RuntimeError("GDN28 invalid native output")
        # Accumulate the four BF16 projections without intermediate BF16 rounding.
        accum=local.float()
        dist.all_reduce(accum,group=self.tp_group)
        return accum.to(local.dtype)

    def _g28_check(self,layer,step,bound,result,ref):
        import json
        w,block=bound[0],ref[11]
        # Reconstruct the legacy projection from the checked recurrence output.
        # No additional recurrence or state transaction.
        qkvz=self.linear.forward(block,w["linear_attn.in_proj_qkvz.weight"])
        z=qkvz[:,2560:].reshape(-1,128)
        x=ref[0].reshape(-1,128)
        legacy=self.catalog.call("qwen4exp.gdn_norm@1",{"hidden":128},x,
            w["linear_attn.norm.weight"],z,self.text.eps,self.text.output_gate)
        full=self.tp_concat(legacy.reshape(4,1536))
        expected=self.linear.forward(full,w["linear_attn.out_proj.weight"])
        delta=result[1].float()-expected.float()
        relative=float(delta.norm()/expected.float().norm().clamp_min(1e-8))
        maximum=float(delta.abs().max())
        if not bool(torch.isfinite(delta).all()) or not relative<0.05:
            raise RuntimeError(f"GDN28 invalid projection {layer} {step} {relative} {maximum}")
        print("GDN28_CHECK",json.dumps(dict(layer=layer,rank=self.expert_group.rank,step=step,
            relative=relative,maximum=maximum,changed=int((delta!=0).sum()))),flush=True)

    def _hc38(self,x,b,g,weights=None):
        from .hc38 import combine38
        return combine38(x,b,g,weights)

    @staticmethod
    def _up52(w):
        # Only bit 1 of weights_packed. DOWN + injection remains in ND.
        def convert(p):
            x=w[p+"_hyper_connection.input_mix_weight_up.weight"]
            if x.shape!=(10240,320) or x.dtype!=torch.bfloat16:
                raise RuntimeError("HC52 incompatible UP matrix")
            return x.reshape(10240,20,16).permute(1,0,2).contiguous().view(10240,320)
        return convert("attn"),convert("mlp")

    @staticmethod
    def _pack68(w):
        log=w["linear_attn.A_log"]
        bias=w["linear_attn.dt_bias"]
        if (log.shape!=(12,) or bias.shape!=(12,) or log.device!=bias.device
                or log.dtype!=torch.float32 or bias.dtype not in (torch.float32,torch.bfloat16)):
            raise RuntimeError("GX68 invalid head parameters")
        return (-log.float().exp()).expand(4,-1).contiguous(),bias.float().expand(4,-1).contiguous()

    @staticmethod
    def _gates68(ba,w,packed=None):
        if ba.shape!=(4,24) or ba.dtype!=torch.bfloat16:
            raise RuntimeError("GX68 unexpected BA")
        if packed is None:
            g=-w["linear_attn.A_log"].float().exp()*torch.nn.functional.softplus(
                ba[:,12:].float()+w["linear_attn.dt_bias"])
        else:
            scale,bias=packed
            g=scale*torch.nn.functional.softplus(ba[:,12:].float()+bias)
        return g.contiguous(),ba[:,:12].sigmoid().contiguous()

    def _g25_eager(self,layer,bound,constants):
        from cloud_ops_turbo import cloud_combine_mix,cloud_mix
        w,residual,_,_=bound
        bank,c,packed,attn_bank,wpack,attn_up,mlp_up=constants[:7]
        backend=self.layer.gdn
        # _g25_check re-enters on the ordinary uncaptured metadata to produce
        # the independent oracle. It must never read the prefetched scratch.
        ahead=backend.forward_metadata.window_plan is packed
        if ahead!=backend.forward_metadata.defer44:
            raise RuntimeError("GDN44 inconsistent window ownership")
        if ahead:
            current=torch.npu.current_stream()
            side=self._shared19_stream
        try:
            if ahead:
                side.wait_stream(current)
                with torch.npu.stream(side):
                    backend.prepare_window35(layer,packed)
                    # Joined by the existing pre-recurrence wait. New zeroed
                    # storage per invocation also covers masked replicas.
                    out48=residual.new_zeros((1,2560),dtype=torch.bfloat16)
            p="attn_hyper_connection."
            block,x,injection=cloud_mix(residual,w[p+"hc_norm.weight"],attn_up if ahead else w[p+"input_mix_weight_up.weight"],
                                        None,attn_bank,True,self.text.hc_streams,self.text.eps,weights_packed=2 if ahead else 0)
            if ahead and len(constants)==10:
                if backend.forward_metadata.gates68 is not constants[7]:
                    raise RuntimeError("GX68 stale gates")
                # Both GEMMs stay on the main stream. Only the pointwise
                # gating runs on the window stream during QKVZ.
                ba=self.linear.forward(block,w["linear_attn.in_proj_ba.weight"])
                side.wait_stream(current)
                with torch.npu.stream(side):
                    constants[7][:]=self._gates68(ba,w,constants[8:])
                qkvz=self.linear.forward(block,w["linear_attn.in_proj_qkvz.weight"])
            else:
                qkvz=self.linear.forward(block,w["linear_attn.in_proj_qkvz.weight"])
                ba=self.linear.forward(block,w["linear_attn.in_proj_ba.weight"])
        finally:
            if ahead:
                current.wait_stream(side)
        core,z=self.layer.forward_gdn(layer,qkvz,ba,w)
        core=core.view(4,12,128)
        # The fixed tail is complete. Neither the projection nor the HC mixer
        # reads live conv or staged windows. Reuse the shared expert's stream
        # and its existing join before row publication.
        try:
            if ahead:
                side.wait_stream(current)
                with torch.npu.stream(side):
                    backend.finish_window44(layer,packed)
            projected=self._g28_out(core,z,w,wpack)
            local,full=core,projected
            prefix="mlp_hyper_connection."
            h,b,g=cloud_combine_mix(x,w[prefix+"hc_norm.weight"],mlp_up if ahead else w[prefix+"input_mix_weight_up.weight"],
                                   projected,injection,None,bank,True,self.text.hc_streams,self.text.eps,weights_packed=2 if ahead else 0)
            if ahead:
                *joint,gate96=self._serve48(h,w,c,out48,g)
            else:
                joint=self._shared19_serve(h,w,c)
        except BaseException:
            if ahead:
                current.wait_stream(side)
            raise
        if joint[0].dtype!=b.dtype or h.dtype!=b.dtype:
            raise RuntimeError("JOINT26 HC dtype mismatch")
        if ahead:
            from .hc38 import combine38
            final=combine38(b,joint[0],g,gate96)
        else:
            final=self._hc38(b,joint[0],g)
        return local,full,h,b,g,*joint,block,x,injection,final

    def _g25_capture(self,layer,residual,w,meta,key):
        from dataclasses import replace
        backend=self.layer.gdn
        state=backend.states
        m=backend.forward_metadata
        if int(m.lanes.item())!=0:
            raise RuntimeError("GDN25 expected lane zero")
        conv=state.bind(layer).buffers()["conv"]
        idx=m.mamba_cache_indices.long().clamp_min(0)
        initial=conv.index_select(0,idx)
        stage=state.verify_buffers(layer)
        original=[s[:1].clone() for s in stage]
        shape=(conv.device,conv.shape[1],conv.shape[2]+1,4,False)
        if not hasattr(self,"_gdn_window_plans"):self._gdn_window_plans={}
        if shape not in self._gdn_window_plans:
            self._gdn_window_plans[shape]=backend.make_window_plan(*shape)
        packed=backend.make_cloud_window_plan(self._gdn_window_plans[shape],w["linear_attn.conv1d.weight"],0)
        a=packed[0]
        packed=((*a[:4],(*a[4],self._g25_batch[3]),a[5]),*packed[1:])
        prefix="mlp_hyper_connection."
        bank=torch.cat((w[prefix+"input_mix_weight_down.weight"],w[prefix+"block_inject_weight.weight"]))
        p="attn_hyper_connection."
        attn_bank=torch.cat((w[p+"input_mix_weight_down.weight"],w[p+"block_inject_weight.weight"]))
        c=self.layer.moe.static(residual,w,cache_router=True)
        self._mc2_pack(w,c)
        self._gm96_mask(c)
        if not hasattr(self,"_shared19_stream"):
            self._shared19_stream=torch.npu.Stream()
            print("SHARED19_STREAM",self.expert_group.rank,flush=True)
        self._moe_static[layer,"joint"]=c
        bound=(w,residual.contiguous().clone(),*meta)
        constants=bank,c,packed,attn_bank,self._g28_pack(w),*self._up52(w)
        addr=self._g29_addresses(bound,constants)
        token=(self._mc2_name,state.generation,self._cached[0])
        stream=self._hc_stream
        current=torch.npu.current_stream()
        graph=torch.npu.NPUGraph()
        def restore():
            conv.index_copy_(0,idx,initial)
            for t,old in zip(stage,original,strict=True):t[:1].copy_(old)
        backend.forward_metadata=replace(m,mamba_cache_indices=meta[0],lanes=meta[1],window_plan=packed,defer44=True)
        try:
            stream.wait_stream(current)
            with torch.npu.stream(stream):
                self._g25_eager(layer,bound,constants)
            current.wait_stream(stream)
            restore()
            stream.wait_stream(current)
            with torch.npu.graph(graph,pool=self._hc_pool,stream=stream):
                result=self._g25_eager(layer,bound,constants)
        finally:
            backend.forward_metadata=m
            current.wait_stream(stream)
            restore()
        self._hc_sites[key]=[graph,result,bound,addr,constants,token,0]
        print("GDN25_CAPTURED",self.expert_group.rank,layer,flush=True)
        print("GDN31_MODE",self.expert_group.rank,layer,"fp31",flush=True)
        print("JOINT29_SITE",self.expert_group.rank,layer,"joint29",flush=True)
        print("GDN36_CAPTURED",self.expert_group.rank,layer,"direct",flush=True)

    def _stage68(self,layer,residual,w,meta):
        backend=self.layer.gdn
        state=backend.states
        m=backend.forward_metadata
        if int(m.lanes.item())!=0:
            raise RuntimeError("GDN25 expected lane zero")
        conv=state.bind(layer).buffers()["conv"]
        idx=m.mamba_cache_indices.long().clamp_min(0)
        initial=conv.index_select(0,idx)
        stage=state.verify_buffers(layer)
        original=[s[:1].clone() for s in stage]
        shape=(conv.device,conv.shape[1],conv.shape[2]+1,4,False)
        if not hasattr(self,"_gdn_window_plans"):self._gdn_window_plans={}
        if shape not in self._gdn_window_plans:
            self._gdn_window_plans[shape]=backend.make_window_plan(*shape)
        packed=backend.make_cloud_window_plan(self._gdn_window_plans[shape],w["linear_attn.conv1d.weight"],0)
        a=packed[0]
        packed=((*a[:4],(*a[4],self._g25_batch[3]),a[5]),*packed[1:])
        prefix="mlp_hyper_connection."
        bank=torch.cat((w[prefix+"input_mix_weight_down.weight"],w[prefix+"block_inject_weight.weight"]))
        p="attn_hyper_connection."
        attn_bank=torch.cat((w[p+"input_mix_weight_down.weight"],w[p+"block_inject_weight.weight"]))
        c=self.layer.moe.static(residual,w,cache_router=True)
        self._mc2_pack(w,c)
        self._gm96_mask(c)
        if not hasattr(self,"_shared19_stream"):
            self._shared19_stream=torch.npu.Stream()
            print("SHARED19_STREAM",self.expert_group.rank,flush=True)
        self._moe_static[layer,"joint"]=c
        bound=(w,residual.contiguous().clone(),*meta)
        constants=bank,c,packed,attn_bank,self._g28_pack(w),*self._up52(w)
        def restore():
            conv.index_copy_(0,idx,initial)
            for t,old in zip(stage,original,strict=True):t[:1].copy_(old)
        return bound,(*constants,[],*self._pack68(w)),(self._mc2_name,state.generation,self._cached[0]),restore

    def _marks68(self,layer):
        print("GDN25_CAPTURED",self.expert_group.rank,layer,flush=True)
        print("GDN31_MODE",self.expert_group.rank,layer,"fp31",flush=True)
        print("JOINT29_SITE",self.expert_group.rank,layer,"joint29",flush=True)
        print("GDN36_CAPTURED",self.expert_group.rank,layer,"direct",flush=True)

    def _group68(self,start,residual,weights,meta):
        from dataclasses import replace
        backend=self.layer.gdn
        m=backend.forward_metadata
        state=backend.states
        layers=range(start,start+3)
        if (start not in range(4,48,4) or any(self.text.layer_types[l]!="linear_attention"
                or l+1 in self.text.ple_layer_ids for l in layers)):
            raise RuntimeError("GX68 invalid group")
        key=(start,"gx68")
        if key not in self._hc_sites:
            parts=[self._stage68(l,residual,weights[l],meta) for l in layers]
            stream=self._hc_stream
            current=torch.npu.current_stream()
            graph=torch.npu.NPUGraph()
            def restore():
                current.wait_stream(stream)
                for part in parts:
                    part[-1]()
            def invoke():
                rows=[]
                x=parts[0][0][1]
                for l,(bound,constants,token,_) in zip(layers,parts,strict=True):
                    backend.forward_metadata=replace(m,mamba_cache_indices=meta[0],lanes=meta[1],
                                                     window_plan=constants[2],defer44=True,gates68=constants[7])
                    live=(bound[0],x,*meta)
                    result=self._g25_eager(l,live,constants)
                    rows.append((result,live,constants,token))
                    x=result[-1]
                return rows
            try:
                stream.wait_stream(current)
                with torch.npu.stream(stream):
                    invoke()
                restore()
                stream.wait_stream(current)
                with torch.npu.graph(graph,pool=self._hc_pool,stream=stream):
                    rows=invoke()
            finally:
                backend.forward_metadata=m
                restore()
            sites=[]
            for l,(result,bound,constants,token) in zip(layers,rows,strict=True):
                if len(constants[7])!=2:
                    raise RuntimeError('GX68 capture missing side gates')
                addr=self._g29_addresses(bound,constants)
                sites.append([graph,result,bound,addr,constants,token,0])
                self._marks68(l)
            self._hc_sites[key]=sites
        sites=self._hc_sites[key]
        graph=sites[0][0]
        n=sites[0][-1]
        x=residual
        for l,site in zip(layers,sites,strict=True):
            g,result,bound,addr,constants,token,step=site
            buf=bound[1]
            if (g is not graph or step!=n or bound[0] is not weights[l] or bound[2] is not meta[0]
                    or bound[3] is not meta[1] or (l!=start and buf is not x)
                    or buf.shape!=x.shape or buf.device!=x.device or buf.dtype!=x.dtype
                    or token!=(self._mc2_name,state.generation,self._cached[0])
                    or addr!=self._g29_addresses(bound,constants)):
                raise RuntimeError("GX68 captured input or state changed")
            x=result[-1]
        sites[0][2][1].copy_(residual)
        check=n<3 or 39<=n<42
        if check:
            idx=m.mamba_cache_indices.long().clamp_min(0)
            snapshots=[]
            for l in layers:
                live=state.bind(l).buffers()
                snapshots.append(tuple(live[k].index_select(0,idx) for k in ("conv","temporal")))
        graph.replay()
        if check:
            for l,site,old in zip(layers,sites,snapshots,strict=True):
                self._g25_check(l,site,old)
            print("GX68_MATCH",self.expert_group.rank,start,n+1,flush=True)
        for site in sites:
            self._gdn_calls+=1
            site[-1]+=1
        return x


    def _g25_check(self,layer,site,snapshot68=None):
        import torch.distributed as dist
        graph,result,bound,addr,constants,token,n=site
        state=self.layer.gdn.states
        m=self.layer.gdn.forward_metadata
        if int(m.lanes.item())!=0:
            raise RuntimeError("GDN25 verification lane changed")
        live=state.bind(layer).buffers()
        conv,temporal=live["conv"],live["temporal"]
        idx=m.mamba_cache_indices.long().clamp_min(0)
        slots=state.verify_buffers(layer)
        if snapshot68 is None:
            initial=conv.index_select(0,idx)
            initial_t=temporal.index_select(0,idx)
            graph.replay()
        else:
            initial,initial_t=snapshot68
        after=conv.index_select(0,idx)
        staged=[s[:1].clone() for s in slots]
        conv.index_copy_(0,idx,initial)
        # Oracle uses the original uncaptured conv implementation before the
        # same TP4 gather, full projection, HC and shared-expert path.
        ref=self._g25_eager(layer,bound,constants)
        self._g28_check(layer,n+1,bound,result,ref)
        # As in mg26, captured outputs compare exactly to their *own* eager
        # implementation. Catalog HC is a different numerical implementation.
        pairs=list(zip(result,ref,strict=True))
        if len(pairs)!=15:
            raise RuntimeError("JOINT27 unexpected captured output count")
        pairs[7]=(result[7],ref[7]*2)
        pairs.extend([(after,conv.index_select(0,idx)),(initial_t,temporal.index_select(0,idx))])
        pairs.extend((a,b[:1]) for a,b in zip(staged,slots,strict=True))
        rank=self.expert_group.rank
        # Keep bit positions invariant even for ranks without a valid raw row.
        bad=sum(1<<j for j,(a,b) in enumerate(pairs)
                if not (j==10 and rank>=4) and
                (a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b)))
        # Compare the new injection against the original catalog on each audit.
        if not (bool(torch.isfinite(result[6]).all()) and bool(torch.isfinite(result[5]).all())):
            bad |= 1<<24
        check38=self._combine(result[3],result[5],result[4])
        if (check38.dtype!=result[-1].dtype or check38.shape!=result[-1].shape
                or not torch.equal(check38,result[-1])):
            bad |= 1<<22
        if snapshot68 is not None:
            ba=self.linear.forward(result[11],bound[0]["linear_attn.in_proj_ba.weight"])
            gates=self._gates68(ba,bound[0])
            if not all(a.shape==b.shape and a.dtype==b.dtype and torch.equal(a,b)
                       and bool(torch.isfinite(a).all()) for a,b in zip(constants[7],gates,strict=True)):
                bad |= 1<<23
        if n==0:
            original=self._mix(bound[1],bound[0],"attn")
            errors=[]
            for k,(a,b) in enumerate(zip(result[11:14],original,strict=True)):
                err=float("inf")
                if a.dtype==b.dtype and a.shape==b.shape:
                    err=float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-6))
                errors.append(err)
                if not err<=.02:bad|=1<<(19+k)
            print("FUSED_HC",layer,"attn",errors,flush=True)
        flag=torch.tensor([bad],device=initial.device,dtype=torch.int32)
        dist.all_reduce(flag,group=self.expert_group.device_group)
        if flag.item():
            raise RuntimeError(f"JOINT27 replay layer={layer} step={n+1} rank={rank} local={bad}")
        if n==0:
            print("HC_LINK_OK",layer,flush=True)
            print("JOINT27_HC",rank,layer,*errors,flush=True)
        print("GDN38_MATCH",rank,layer,n+1,"all",flush=True)
        print("GDN44_MATCH",rank,layer,n+1,flush=True)
        print("GR48_MATCH",rank,layer,n+1,flush=True)
        print("HC52_MATCH",rank,layer,n+1,flush=True)
        self._shared19_check(layer,n+1,bound[0],result[2:11],dual96=True)
        print("GM96_MATCH",rank,layer,n+1,flush=True)
        print("JOINT26_MATCH",self.expert_group.rank,layer,n+1,flush=True)
        if n<2:
            self._gdn_checks+=1
            print("GDN22_MATCH",self.expert_group.rank,layer,self._gdn_checks,constants[2][0][-1],flush=True)
        if n==2:print("JOINT_MATCH",layer,flush=True)
        print("GDN25_MATCH",self.expert_group.rank,layer,n+1,flush=True)
        print("GN79_MATCH",self.expert_group.rank,layer,n+1,flush=True)

    def _verify_replay(self, layer, block, w):
        from dataclasses import replace
        backend = self.layer.gdn
        m = backend.forward_metadata
        if m is None or not m.verify or m.graph or m.steps != 4 or m.lanes is None or m.lanes.numel()!=1:
            return self._gdn(layer, block, w)
        key = (layer, "verify_gdn")
        inputs = (block, m.mamba_cache_indices, m.lanes)
        # Verification advances the live convolution window as well as the staged windows.
        checking = self._gdn_calls < 72
        if checking or key not in self._hc_sites:
            conv = backend.states.bind(layer).buffers()["conv"]
            idx = m.mamba_cache_indices.long().clamp_min(0)
            initial = conv.index_select(0, idx)
        if key not in self._hc_sites:
            buf = tuple(t.contiguous().clone() for t in inputs)
            graph = torch.npu.NPUGraph()
            plan = backend.make_window_plan
            if int(m.lanes.item()) != 0:
                raise RuntimeError("single-request verify requires eager lane zero")
            if not hasattr(self, "_gdn_window_plans"):
                self._gdn_window_plans = {}
            shape = (conv.device, conv.shape[1], conv.shape[2] + 1, m.steps, False)
            if shape not in self._gdn_window_plans:
                self._gdn_window_plans[shape] = plan(*shape)
                print("GDN_WINDOWS", shape, flush=True)
            packed_plan=backend.make_cloud_window_plan(self._gdn_window_plans[shape],w["linear_attn.conv1d.weight"],0)
            backend.forward_metadata = replace(m, mamba_cache_indices=buf[1], lanes=buf[2],
                                               window_plan=packed_plan)
            try:
                self._hc_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(self._hc_stream):
                    self._gdn(layer, buf[0], w)
                torch.npu.current_stream().wait_stream(self._hc_stream)
                conv.index_copy_(0, idx, initial)
                with torch.npu.graph(graph, pool=self._hc_pool, stream=self._hc_stream):
                    result = self._gdn(layer, buf[0], w)
            finally:
                backend.forward_metadata = m
                conv.index_copy_(0, idx, initial)
            self._hc_sites[key] = (buf, graph, result,packed_plan,backend.states.generation)
        buf, graph, result,packed_plan,gen = self._hc_sites[key]
        if gen!=backend.states.generation:
            raise RuntimeError("GDN22 graph bound to stale state")
        for dst, src in zip(buf,inputs,strict=True):
            assert dst.shape == src.shape and dst.dtype == src.dtype
            dst.copy_(src)
        graph.replay()
        self._gdn_calls += 1
        if checking:
            slots = backend.states.verify_buffers(layer)
            snapshots = [s.index_select(0,m.lanes.long()).clone() for s in slots]
            after = conv.index_select(0, idx)
            conv.index_copy_(0, idx, initial)
            expect = self._gdn(layer,block,w)
            if not torch.equal(after, conv.index_select(0, idx)):
                raise RuntimeError(f"replayed GDN live conv mismatch {layer}")
            if not torch.equal(result,expect):
                raise RuntimeError(f"replayed GDN output mismatch {layer}")
            for i,(saved,current) in enumerate(zip(snapshots,slots,strict=True)):
                if not torch.equal(saved,current.index_select(0,m.lanes.long())):
                    raise RuntimeError(f"replayed GDN state mismatch {layer}/{i}")
            self._gdn_checks += 1
            print("GDN22_MATCH",self.expert_group.rank,layer,self._gdn_checks,packed_plan[0][-1],flush=True)
        return result


    def _prefill_moe_dp24(self, block, weights):
        pair = getattr(self, "_dual24", None)
        group = self.expert_group
        if pair is None:
            return self.layer.forward_moe(block, weights, group=group, expert_start=self.expert_start)
        import torch.distributed as dist
        domain, n = pair
        if (group is None or group.size != 8 or group.device_group is None
                or group.rank not in range(8) or group.rank // 4 != domain
                or self.tp_rank != group.rank % 4 or self.expert_start != 64 * group.rank
                or dist.get_world_size(group.device_group) != 8
                or dist.get_rank(group.device_group) != group.rank
                or dist.get_world_size(self.tp_group) != 4 or dist.get_rank(self.tp_group) != self.tp_rank
                or self.draft_tokens != 4 or n <= 0 or n % 4 or block.shape != (n, 2560)
                or block.dtype not in (torch.bfloat16, torch.float32) or block.device.type != "npu"):
            raise RuntimeError("DP24 requires equal TP4 tails on ordered EP8")
        # TP4 replicates the post-attention HC block. Send one quarter per rank.
        width = n // 4
        shard = block.narrow(0, self.tp_rank * width, width).contiguous()
        both = block.new_empty((2 * n, block.shape[1]))
        dist.all_gather_into_tensor(both, shard, group=group.device_group)
        # Preserve each route/GMM shape and both original FP32 reductions.
        if not torch.equal(both[domain*n:(domain+1)*n],block):
            raise RuntimeError("DP24 block mismatch")
        a = self.layer.forward_moe(both[:n], weights, group=group, expert_start=self.expert_start)
        b = self.layer.forward_moe(both[n:], weights, group=group, expert_start=self.expert_start)
        return a if domain == 0 else b

    def _target(self, input_ids: torch.Tensor, positions: torch.Tensor,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        import time, os, json
        clock = time.perf_counter_ns
        replay = input_ids.numel()==4 and self.layer.gdn.forward_metadata is not None and self.layer.gdn.forward_metadata.verify
        times = [clock()]
        weights = self._all_weights()
        ticket58=None
        early71=_early71(self,input_ids) if replay and inputs_embeds is None else None
        if (replay and self.text.layers>=2 and self.text.layer_types[0]=="linear_attention"
                and tuple(self.text.ple_layer_ids)==(2,)):
            ticket58=self.layer.ple._start58(input_ids,weights[1])
        try:
            meta25=self._g25_prepare(self.layer.gdn.forward_metadata) if replay else None
            top = weights[self.text.layers]
            if inputs_embeds is None:
                if _retire71(self,input_ids,early71):
                    raise ValueError("image placeholders require merged vision embeddings; use the multimodal input boundary")
                hidden = self.embedding.embed(input_ids, top[MAIN + ".embed_tokens.weight"])
            else:
                if inputs_embeds.shape != (input_ids.numel(), self.text.hidden):
                    raise ValueError("merged embeddings must be single-stream [tokens, hidden]")
                hidden = inputs_embeds
            residual = hidden.repeat(1, self.text.hc_streams)
            times.append(clock())
            skip68=0
            for layer, kind in enumerate(self.text.layer_types):
                if layer<skip68:
                    times.extend([clock()]*8)
                    continue
                times.append(clock())
                w = weights[layer]
                if layer + 1 in self.text.ple_layer_ids:
                    if layer==1 and ticket58 is not None:
                        ready60,ticket58=ticket58,None
                        ready60[0].synchronize()
                        residual=residual+self.layer.ple.forward(layer,residual,w,input_ids,ready60)
                        del ready60
                    else:
                        residual = residual + self.layer.forward_ple(layer, residual, w, input_ids)
                times.append(clock())
                if replay and kind=="linear_attention":
                    # All seven original timing slots now correspond to one actual submission.
                    if layer in range(4,48,4):
                        residual=self._group68(layer,residual,weights,meta25)
                        skip68=layer+3
                    else:
                        residual=self._g25_run(layer,residual,w,meta25)
                    times.extend([clock()]*6)
                    continue
                if replay and kind=="full_attention":
                    merged27=self.layer.qsa.joint27(self,layer,residual,positions,w)
                    if merged27 is not None:
                        residual=merged27
                        times.extend([clock()]*6)
                        continue
                block, before, injection = self._hc_replay(layer,"attn",(residual,),w) if replay else self._mix(residual, w, "attn")
                times.append(clock())
                attn = self._gdn(layer,block,w) if kind=="linear_attention" else self.layer.forward_qsa(
                    layer,block,positions,w)
                if kind=="linear_attention":
                    attn=self.linear.forward(self.tp_concat(attn),w["linear_attn.out_proj.weight"])
                times.append(clock())
                residual=before if replay else self._combine(before,attn,injection)
                times.append(clock())
                if replay:
                    block,before,injection,routed,shared=self._joint_mlp(layer,before,attn,injection,w)
                else:
                    block,before,injection=self._mix(residual,w,"mlp")
                times.append(clock())
                if replay:
                    total = routed  # SHARED19 carries the merged four-row BF16 tensor.
                    if before.dtype != block.dtype:
                        raise RuntimeError("HC end dtype changed")
                    times.append(clock())
                    residual,mlp = self._hc_replay(layer,"end",(before,total,injection,shared),w)
                else:
                    mlp = self._prefill_moe_dp24(block, w)
                    times.append(clock())
                    residual = self._combine(before, mlp, injection)
                times.append(clock())
        finally:
            if ticket58 is not None:
                ticket58[0].synchronize()
        if not hasattr(self, '_probe_sink'):
            self._probe_sink = open('/run/rsinfer-tpot13/tune-1214/trace/worker-'+str(os.getpid())+'.jsonl','x')
        print(json.dumps([input_ids.numel(), times, list(self.text.layer_types), {}, [getattr(self,"_hc_replays",0),getattr(self,"_hc_checks",0),getattr(self,"_gdn_calls",0),getattr(self,"_gdn_checks",0)]]),file=self._probe_sink,flush=True)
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

    def _head56(self,hidden,drafts,greedy,meta,ticket,key,site):
        if ticket is None:
            return self._draft_piece('mtp25_tv40',(hidden,drafts),greedy)
        if (self.layer.qsa.metadata is not meta or meta.decode_cache.pop("th94",None) is not ticket
                or len(ticket)!=4 or ticket[0] is not self or self._tv40_site is not site
                or self._draft_generation!=self._cached[0] or key not in self._draft_sites
                or key[1]!=tuple((tuple(t.shape),t.dtype,t.device) for t in (hidden,drafts))):
            raise RuntimeError("TH94 missing or stale QSA validation")
        _,device_flag,host,event=ticket
        # Queue only the captured read-only head. No winner, accept length,
        # state commit or draft publication can escape before this fence.
        try:
            result=self._draft_piece('mtp25_tv40',(hidden,drafts),greedy)
        finally:
            event.synchronize()
        if not bool(host):
            raise RuntimeError("NATIVE15 nonfinite attention or gate")
        n=site[4]+1
        if n in (2,3,4,40,41,42) or n%128==0:
            if not bool(device_flag):
                raise RuntimeError("TH94 validation transfer mismatch")
            print("TH94_MATCH",self.expert_group.rank,n,flush=True)
        return result

    def verify40(self,ids,positions,view,drafts):
        import torch.distributed as dist
        top=self._all_weights()[self.text.layers]
        head=top["lm_head.weight"]
        if (self.tp_rank not in range(4) or self.expert_group.size!=8 or self.draft_tokens!=4
                or head.shape!=(248320,2560) or not head.is_contiguous()
                or head.dtype!=torch.bfloat16 or torch.npu.is_current_stream_capturing()):
            raise RuntimeError("TV40 invalid greedy head binding")
        stamp=(self._cached[0],self.tp_rank,self.catalog.version,head.data_ptr(),head.device)
        site=getattr(self,"_tv40_site",None)
        if site is None or site[0][0]!=stamp[0]:
            self._tv40_site=site=[stamp,top,head,self.tp_group,0]
        if site[0]!=stamp or site[1] is not top or site[2] is not head or site[3] is not self.tp_group:
            raise RuntimeError("TV40 stale head binding")
        rope,merged=self._multimodal_inputs(ids,positions,view)
        self._verify_rope=view,positions,rope
        meta56=self.layer.qsa.metadata
        key56=('mtp25_tv40',(((4,10240),head.dtype,head.device),
                              (tuple(drafts.shape),drafts.dtype,drafts.device)),False)
        ticket56=None
        if (site[4]>0 and meta56 is not None and self.text.layers==48
                and "mtp35" in meta56.decode_cache and getattr(self,"_draft_generation",None)==self._cached[0]
                and key56 in getattr(self,"_draft_sites",{})):
            if "th94" in meta56.decode_cache or "native15_finite" in meta56.decode_cache:
                raise RuntimeError("TH94 reused QSA transaction")
            ticket56=meta56.decode_cache["th94"]=[self]
        hidden=self._target(ids,rope,merged)
        offset=self.tp_rank*62080
        shard=dict(top)
        shard["lm_head.weight"]=head.narrow(0,offset,62080)
        def greedy(state,proposal):
            local=self._logits(state,shard)
            pair=_mtp_pack(local,offset)
            gathered=pair.new_empty((16,2))
            dist.all_gather_into_tensor(gathered,pair.contiguous(),group=self.tp_group)
            from .hc38 import accept76
            tokens,keep,end89,last89,unused89=accept76(gathered,proposal)
            return tokens,keep,local,end89,last89,unused89
        tokens,keep,local,end89,last89,unused89=self._head56(hidden,drafts,greedy,meta56,ticket56,key56,site)
        site[4]+=1
        n=site[4]
        full=None
        if n<=8 or n in (40,41,42) or n%128==0:
            full=_tv72(self,hidden,local,top,offset)
        # Leave no graph-backed mutable storage in a Step, even under overlap.
        # Only commit and this step's draft extend may read these graph views.
        # The Step and Accepted objects retain independent tensors as before.
        return tokens.clone(),keep.clone(),hidden,full,n,self.expert_group.rank,(end89,last89,unused89)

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
            m35=self.layer.qsa.metadata
            hint35=m35.decode_cache.get("mtp35") if m35 is not None else None
            if hint35 is not None and hint35[0] is plan:
                if (positions is not hint35[6] or request_ids!=[hint35[1]] or starts!=[hint35[3]]
                        or counts!=[hint35[4]] or self._rope_offsets.get(hint35[1],0)!=hint35[5]):
                    raise RuntimeError("MTP35 stale rotary coordinate")
                return hint35[8],None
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
                    self.layer.qsa._rope16_prompts.pop(previous,None)
                    self.layer.qsa._full23_prompts.pop(previous,None)
                self._vision_owners[row] = rid
                self._vision_inputs[rid] = full_images
                from .positions import prompt_positions

                all_axes, following = prompt_positions(
                    prompt_length, [(start, grid) for start, grid, _ in full_images], layout.merge, ids.device)
                self._rope_offsets[rid] = following - prompt_length
                # Keep only origin triples, not the complete prompt backing storage.
                self.layer.qsa._full23_prompts[rid] = all_axes
                self.layer.qsa._rope16_prompts[rid] = all_axes[:,::self.text.indexer_compress].contiguous()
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

    def _begin_mtp26(self):
        if getattr(self,'_mtp26_pending',None) is not None:
            raise RuntimeError('MTP26 unfinished step')
        self._mtp26_pending=(None,[])

    def _publish05(self,*args):
        from .hc38 import publish05
        publish05(*args)

    def _finish_mtp26(self):
        generation,flags=self._mtp26_pending
        if flags:
            if len(flags)!=4 or generation!=self._cached[0]:
                raise RuntimeError('MTP26 missing validation')
            self._mtp26_steps=getattr(self,'_mtp26_steps',0)+1
            if self._mtp26_steps in (1,8,40,41,42) or self._mtp26_steps%128==0:
                print('MTP26_VALID',self.expert_group.rank,self._mtp26_steps,2,1,flush=True)
        self._mtp26_pending=None

    def _draft_piece(self, part, tensors, eager, oracle38=None,check53=None):
        generation = self._cached[0]
        if getattr(self, "_draft_generation", None) != generation or not hasattr(self, "_draft_sites"):
            self._draft_generation = generation
            self._draft_sites = {}
            self._draft_stream = torch.npu.Stream()
        key = (part, tuple((tuple(t.shape), t.dtype, t.device) for t in tensors), oracle38 is not None)
        # Stable upstream NPUGraph outputs only. Indices, row metadata,
        # positions and selected groups are always copied into owned buffers.
        bound=(0,1,3,4,5,8,9,10) if part in ('mtp25_li27_done','mtp25_li27_open') else ()
        if key not in self._draft_sites:
            # Use independent pools. Input and HC branches can live across unrelated graphs.
            graph = torch.npu.NPUGraph()
            buffers = tuple(t if i in bound else t.contiguous().clone() for i,t in enumerate(tensors))
            stream = self._draft_stream
            current = torch.npu.current_stream()
            stream.wait_stream(current)
            with torch.npu.stream(stream):
                eager(*buffers)
            current.wait_stream(stream)
            with torch.npu.graph(graph, stream=stream):
                outputs = eager(*buffers)
            self._draft_sites[key] = [graph, buffers, outputs, 0]
        site = self._draft_sites[key]
        graph, buffers, outputs, checks = site
        for i,(buf,t) in enumerate(zip(buffers,tensors,strict=True)):
            if i in bound:
                if buf is not t:
                    raise RuntimeError(f'MTP26 stale upstream output {part}/{i}')
            else:
                buf.copy_(t)
        graph.replay()
        if bound and checks==0:
            site[3]=1
            print('MTP26_LINK',self.expert_group.rank,part,tensors[0].size(0),len(bound),flush=True)
        if checks < 8 and part != 'hc_mtp24' and not part.startswith('mtp25_'):
            refs = (oracle38 or eager)(*tensors)
            actual53=check53(*outputs) if check53 is not None else outputs
            for ref, value in zip(refs, actual53, strict=True):
                if (ref.shape != value.shape or ref.dtype != value.dtype
                        or not torch.equal(ref.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))):
                    raise RuntimeError(f"MTP graph mismatch {key} on replay {checks+1}")
            site[3] += 1
            if site[3] == 8:
                print("DRAFT_GRAPH_EXACT", part, tensors[0].size(0), site[3], flush=True)
        return outputs

    def _draft_decode_graph(self, input_ids, positions, hidden, last_index, *, top1=False):
        # Only the eager multimodal D3 chain and its extend for one live request.
        if (input_ids.device.type != 'npu' or self.draft_tokens != 4 or input_ids.numel() not in (1, 4)
                or last_index.numel() != 1 or torch.npu.is_current_stream_capturing()):
            logits, selected = self.draft_forward(input_ids, positions, hidden, last_index)
            return (logits.argmax(dim=-1) if top1 else logits), selected
        weights = self._all_weights()
        top, mtp, layer = weights[self.text.layers], weights[-2], weights[-1]

        def before_qsa(ids, source):
            embeds = self.embedding.embed(ids, top[MAIN + ".embed_tokens.weight"])
            embeds = self.norm.gemma_rms(embeds, mtp["pre_fc_norm_embedding.weight"], self.text.eps)
            embeds = self.linear.forward(embeds, mtp["fc_embedding.weight"])
            value = self.norm.gemma_rms(source, mtp["pre_fc_norm_hidden.weight"], self.text.eps)
            value = value.view(-1, self.text.hc_streams, self.text.hidden)
            value = self.linear.forward(value, mtp["fc_hidden.weight"])
            residual = (embeds.unsqueeze(-2) + value).flatten(-2)
            return self._mix(residual, layer, "attn")

        n=input_ids.numel()
        use24=(self.expert_group is not None and self.expert_group.size==8
               and self.text.top_k==10 and self.text.experts==512 and self.text.hidden==2560
               and hidden.dtype==torch.bfloat16 and self.expert_start==64*self.expert_group.rank
               and layer["mlp.experts.gate_up"].dtype==layer["mlp.experts.down"].dtype==hidden.dtype
               and layer["mlp.experts.gate_up"].shape==(64,1280,2560)
               and layer["mlp.experts.down"].shape==(64,2560,640))
        if use24:
            mask24,checks24=_mtp24_prepare(self,layer,n,input_ids.device)

        def before_moe(state, attn, injection, checks70=None):
            residual = inject39(state,attn,injection) if pack38 is not None else self._combine(state,attn,injection)
            values=(_draft_hc39(residual,pack38[3],self.text.eps,checks70 is not None) if pack38 is not None
                    else self._mix(residual,layer,"mlp"))
            if use24:
                if pack38 is not None and checks70 is not None:
                    return (*values[:2],*_mtp24_serve(self,values[0],layer,mask24,checks70,values[2]))
                return (*values,*_mtp24_serve(self,values[0],layer,mask24,checks70))
            return values

        # Split only the last linear map; retain the exact HC mixer.
        head = mtp["lm_head.weight"] if "lm_head.weight" in mtp else top["lm_head.weight"]
        split = top1 and 4 <= head.shape[0] <= 2**24 and head.shape[0] % 4 == 0
        if split:
            width = head.shape[0]//4
            offset = self.tp_rank * width
            shard = dict(mtp)
            shard["lm_head.weight"] = head[offset:offset+width]

        def after_moe(state, mlp, injection, last):
            residual70=inject39(state,mlp,injection) if pack38 is not None else self._combine(state,mlp,injection)
            selected=residual70.index_select(0,last) if pack38 is not None else residual70[last]
            if split:
                if pack38 is not None:
                    hidden38=_draft_hc39(selected,pack38[4],self.text.eps)[0]
                    local=torch.nn.functional.linear(hidden38,shard["lm_head.weight"]).float()
                else:
                    local=self._logits(selected,shard,mtp=True)
                return _mtp_pack(local, offset), selected, local
            logits = self._logits(selected, mtp, mtp=True)
            return (logits.argmax(dim=-1) if top1 else logits), selected

        pack38=None
        if use24 and split and self.text.hc_streams==4 and self.text.hc_rank==320 and hidden.shape==(n,10240):
            from .hc38 import inject39
            pack38=_prepare38(self,layer,mtp,top)
            def input38(ids,source):
                emb=self.embedding.embed(ids,top[MAIN+".embed_tokens.weight"])
                emb=self.linear.forward(_norm38(emb,pack38[0],self.text.eps),mtp["fc_embedding.weight"])
                value=_norm38(source,pack38[1],self.text.eps).view(-1,4,2560)
                value=self.linear.forward(value,mtp["fc_hidden.weight"])
                return _draft_hc39((emb.unsqueeze(-2)+value).flatten(-2),pack38[2],self.text.eps,True)
            def check53(b,state,unit):
                return b,state,torch.nn.functional.linear(unit,pack38[2][3])
            block,before,injection=self._draft_piece("input",(input_ids,hidden),input38,before_qsa,check53)
            count38=checks24.get(n,0)+1
            if count38<=8 or 40<=count38<=42 or count38%128==0:
                params57=(top[MAIN+".embed_tokens.weight"],mtp["pre_fc_norm_embedding.weight"],
                          mtp["fc_embedding.weight"],mtp["pre_fc_norm_hidden.weight"],mtp["fc_hidden.weight"],
                          *_hc_weights57(layer,"attn"))
                refs=_audit_piece57(self,"input",(input_ids,hidden),before_qsa,params57)
                if count38>8:
                    if any(t.shape!=r.shape or t.dtype!=r.dtype or not torch.equal(t,r)
                           for t,r in zip(check53(block,before,injection),refs,strict=True)):
                        raise RuntimeError('MTP38 changed input HC')
                print('MTP38_CHECK',self.expert_group.rank,n,count38,_MODE38,flush=True)
        else:
            block, before, injection = self._draft_piece("input", (input_ids, hidden), before_qsa)
        if use24 and split:
            attn=self.layer.qsa.forward(self.draft_layer,block,positions,layer,defer25=True)
            return _draft25(self,before,injection,attn,last_index,layer,mtp,head,n,offset,
                            checks24,before_moe,after_moe,pack38 is not None)
        attn = self.layer.forward_qsa(self.draft_layer, block, positions, layer)
        if use24:
            inputs24=(before,attn,injection)
            out24=self._draft_piece('hc_mtp24',inputs24,before_moe)
            block,before,injection,mlp=out24[:4]
            checks24[n]+=1
            k24=checks24[n]
            if k24<=8 or k24 in (40,41,42) or k24%128==0:
                _mtp24_audit(self,layer,out24,k24,inputs24)
            if not out24[-1].item():
                raise RuntimeError('MTP24 nonfinite draft')
        else:
            block, before, injection = self._draft_piece("hc", (before, attn, injection), before_moe)
            mlp = self.layer.forward_moe(block, layer, group=self.expert_group, expert_start=self.expert_start)
        if split:
            packed, selected, local = self._draft_piece(
                "tp_top1", (before, mlp, injection, last_index), after_moe)
            return _mtp_merge(self, packed, selected, local, offset, mtp, input_ids.numel())
        part = "top1" if top1 else "logits"
        result, selected = self._draft_piece(part, (before, mlp, injection, last_index), after_moe)
        # A later graph replay can overwrite both outputs.
        return result.clone(), selected.clone()

    def draft_multimodal_top1(self, input_ids, positions, hidden, last_index, plan):
        if plan.phase != "decode":
            raise ValueError("MTP top1 graph requires a decode plan")
        return self.draft_multimodal(input_ids, positions, hidden, last_index, plan, top1=True)

    def draft_multimodal(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                         last_index: torch.Tensor, plan: BatchPlan, *, top1=False) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift embeddings one token ahead while retaining the target's rotary coordinates."""
        if plan.phase == "decode":
            # Only the immediate extend shares both objects with verification.
            cached = getattr(self, "_verify_rope", None)
            self._verify_rope = None
            if cached is not None and cached[0] is plan and cached[1] is positions:
                rope = cached[2]
            else:
                rope, _ = self._multimodal_inputs(input_ids, positions, plan)
            return self._draft_decode_graph(input_ids, rope, hidden, last_index, top1=top1)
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
        mlp = self._prefill_moe_dp24(block, layer)
        residual = self._combine(before, mlp, injection)
        selected = residual[last_index]
        return self._logits(selected, mtp, mtp=True), selected


_MODE38='static38'

def _prepare38(self,layer,mtp,top):
    stamp=(self._cached[0],self.catalog.version,self.tp_rank,self.text.eps)
    prev=getattr(self,'_pack38',None)
    if prev is None or prev[0][0]!=stamp[0]:
        from .hc38 import probe77
        use77=probe77(self,mtp["fc_hidden.weight"].device)
        def gamma(w):
            return 1.0+w.float()
        def hc(mapping,prefix,inject):
            p=prefix+'.'
            scale=gamma(mapping[p+'hc_norm.weight'])
            down=mapping[p+'input_mix_weight_down.weight']
            up=mapping[p+'input_mix_weight_up.weight']
            inj=mapping[p+'block_inject_weight.weight'] if inject else None
            if (scale.shape!=(10240,) or down.shape!=(320,10240) or up.shape!=(10240,320)
                    or (inject and inj.shape!=(4,10240))):
                raise RuntimeError("MTP38 invalid HC geometry")
            return scale,down,up,inj,use77
        packed=(gamma(mtp['pre_fc_norm_embedding.weight']),gamma(mtp['pre_fc_norm_hidden.weight']),
                hc(layer,'attn_hyper_connection',True),hc(layer,'mlp_hyper_connection',True),
                hc(mtp,'hyper_connection_mixer',False))
        self._pack38=prev=(stamp,layer,mtp,top,packed)
    if prev[0]!=stamp or prev[1] is not layer or prev[2] is not mtp or prev[3] is not top:
        raise RuntimeError('MTP38 stale graph binding')
    return prev[4]


def _norm38(x,scale,eps):
    from .hc38 import norm77
    return norm77(x,scale,eps,1)


def _draft_hc39(x,packed,eps,defer53=False):
    import torch.nn.functional as F
    from .hc38 import norm77,gate77
    scale,down,up,inj,use77=packed
    unit=norm77(x,scale,eps,4)
    low=F.silu(F.linear(unit,down).float()/4).to(x.dtype)
    inject=unit if defer53 else F.linear(unit,inj) if inj is not None else None
    gate=F.linear(low,up).float().sigmoid()
    block=gate77(unit,gate) if use77 else (unit.float()*gate).unflatten(-1,(4,2560)).mean(-2).to(x.dtype)
    return block,x,inject


def _mtp_pack(logits, offset):
    best = logits.argmax(dim=-1, keepdim=True)
    return torch.cat((logits.gather(1, best), (best + offset).float()), dim=1)


def _mtp_select(all_rows):
    # Ranks hold consecutive vocab slices. First winning rank owns the lowest ID.
    winner = all_rows[:,0].argmax(dim=0, keepdim=True)
    return all_rows[:,1].index_select(0, winner).long()


def _mtp_merge(self, packed, selected, local, offset, mtp, n):
    import torch.distributed as dist
    pairs = packed.new_empty((4,2))
    dist.all_gather_into_tensor(pairs, packed.contiguous(), group=self.tp_group)
    token = _mtp_select(pairs)
    if not hasattr(self, "_mtp_vocab_checks"):
        self._mtp_vocab_checks = {}
    count = self._mtp_vocab_checks.get(n, 0) + 1
    if count <= 8 or 40 <= count <= 42:
        full = self._logits(selected, mtp, mtp=True)
        reference = full[:,offset:offset+local.shape[1]]
        if not torch.equal(reference, local) or not torch.equal(full.argmax(dim=-1), token):
            raise RuntimeError(f"MTP TP4 vocabulary check failed n={n} step={count}")
        if count >= 8:
            print("MTP_VOCAB_EXACT", n, count, full.shape[1], flush=True)
    self._mtp_vocab_checks[n] = count
    return token, selected.clone()


def _args24(rank, group, x, ids, mask):
    common=dict(expert_ids=ids,expert_shard_type=0,shared_expert_rank_num=0,
                moe_expert_num=512,global_bs=0,x_active_mask=mask,group_ep=group,
                ep_world_size=8,ep_rank_id=rank,comm_alg='',
                group_tp=group,tp_world_size=1,tp_rank_id=0)
    return dict(common,x=x,expert_token_nums_type=0,scales=None,quant_mode=0)

def _combine24(dispatch,out,hidden,probs):
    common={k:v for k,v in dispatch.items() if k not in ('x','expert_token_nums_type','scales','quant_mode')}
    return dict(common,expand_x=hidden,expert_scales=probs.float(),
                assist_info_for_combine=out[2],ep_send_counts=out[4],
                tp_send_counts=out[5],expand_scales=out[6],comm_quant_mode=0)

def _project24(api,x,ends,gu,down):
    import torch.nn.functional as F
    def mat(input,bank):
        return api.npu_grouped_matmul([input],[bank.transpose(1,2)],group_list=ends,
                split_item=3,group_type=0,output_dtype=x.dtype)[0]
    gate,up=mat(x,gu).chunk(2,-1)
    return mat(F.silu(gate)*up,down)

def _bind53(self,w,device):
    def addr(t):
        return t.data_ptr(),t.shape,t.stride(),t.dtype,t.device
    names=('mlp.gate.weight','mlp.shared_expert.gate_proj.weight',
           'mlp.shared_expert.up_proj.weight','mlp.shared_expert.down_proj.weight',
           'mlp.shared_expert_gate.weight','attn_hyper_connection.block_inject_weight.weight', 'mlp_hyper_connection.block_inject_weight.weight')
    refs=tuple(w[k] for k in names)
    key=(self._cached[0],self.catalog.version,self.expert_group.rank,self.tp_rank,device,tuple(map(addr,refs)))
    state=getattr(self,'_dp53',None)
    if state is None or state[0][0]!=key[0]:
        if refs[0].shape!=(512,2560) or any(v.device!=device for v in refs):
            raise RuntimeError('DP53 weight layout')
        router=refs[0].float()
        self._dp53=state=(key,w,refs,router,addr(router),torch.npu.Stream(),self.expert_group.device_group,self.tp_group)
    if (key!=state[0] or w is not state[1] or state[4]!=addr(state[3])
            or state[6] is not self.expert_group.device_group or state[7] is not self.tp_group
            or any(a is not b for a,b in zip(refs,state[2],strict=True))):
        raise RuntimeError('DP53 stale weights, router, group or device')



def _mtp24_prepare(self,layer,n,device):
    import torch.distributed as dist
    if not hasattr(self,'_mc2_pg'):
        self._mc2_pg=dist.new_group(list(range(8)),backend='hccl')
        self._mc2_name=self._mc2_pg._get_backend(torch.device('npu')).get_hccl_comm_name(self.expert_group.rank)
    if not self._mc2_name:raise RuntimeError('MTP24 no MC2 communicator')
    current=(self._cached[0],self.expert_group.rank,self._mc2_name,device)
    if not hasattr(self,'_mtp24_state') or self._mtp24_state[0][0]!=current[0]:
        self._mtp24_state=(current,layer,{}, {})
    key,bound,masks,checks=self._mtp24_state
    if current!=key or bound is not layer:
        raise RuntimeError('MTP24 stale graph binding')
    if n not in masks:
        masks[n]=torch.full((1,),self.tp_rank<n,dtype=torch.bool,device=device)
        checks[n]=0
    _bind53(self,layer,device)
    return masks[n],checks

def _mtp24_serve(self,x,w,mask,checks70=None,unit53=None):
    import torch.distributed as dist
    import torch_npu as api
    rank=self.expert_group.rank
    n=x.shape[0]
    r=self.tp_rank if self.tp_rank<n else 0
    _,bound,refs,router,_,side,_,_=self._dp53
    current=torch.npu.current_stream()
    if bound is not w or current==side:raise RuntimeError('DP53 invalid capture binding')
    features=x.float()
    ids,p=self.catalog.call('qwen4exp.route@1',{'hidden':self.text.hidden,'experts':self.text.experts},
          features,router,self.text.top_k,self.text.norm_topk_prob)
    side.wait_stream(current)
    try:
        with torch.npu.stream(side):
            if unit53 is not None:
                inject53=torch.nn.functional.linear(unit53,refs[6])
            shared=self.catalog.call('qwen4exp.shared_float@1',{'hidden':self.text.hidden},features,*refs[1:5])
        args=_args24(rank,self._mc2_name,x[r:r+1].clone(),ids[r:r+1].int().contiguous(),mask)
        dispatch=api.npu_moe_distribute_dispatch_v2(**args)
        expand,ends=dispatch[0],dispatch[3]
        if expand.shape!=(80,2560) or expand.dtype!=x.dtype or ends.shape!=(64,) or ends.dtype!=torch.long:
            raise RuntimeError('MTP24 unexpected DispatchV2 output')
        expert=_project24(api,expand,ends,w['mlp.experts.gate_up'],w['mlp.experts.down'])
        local=api.npu_moe_distribute_combine_v2(**_combine24(args,dispatch,expert,p[r:r+1].clone()))
        if local.shape!=(1,2560) or local.dtype!=x.dtype:
            raise RuntimeError('MTP24 unexpected CombineV2 output')
        all_rows=local.new_empty((4,2560))
        dist.all_gather_into_tensor(all_rows,local.contiguous(),group=self.tp_group)
        routed=all_rows[:n]
    finally:
        current.wait_stream(side)
    if checks70 is not None:
        merged,valid=self.layer.qsa._finish70(routed,shared,checks70)
        if unit53 is not None:
            return inject53,merged,routed,shared,ids,p,ends,valid
        return merged,routed,shared,ids,p,ends,valid
    merged=(routed.float()+shared).to(x.dtype)
    return merged,routed,shared,ids,p,ends,torch.isfinite(merged).all()

def _tv72(self,hidden,local,top,offset):
    # Keep the independent full-vocabulary reference and hand the sampler
    # an owned tensor, never the mutable graph result.
    prefix=MAIN+".hyper_connection_mixer."
    weights=(top[prefix+"hc_norm.weight"],top[prefix+"input_mix_weight_down.weight"],
             top[prefix+"input_mix_weight_up.weight"],top["lm_head.weight"])
    if offset!=self.tp_rank*62080:
        raise RuntimeError("DP72 wrong head shard")
    def check(state,shard):
        full=self._logits(state[torch.arange(4,device=state.device)],top)
        part=full[:,offset:offset+62080]
        if part.shape!=shard.shape or full.shape!=(4,248320):
            raise RuntimeError("TV40 local projection mismatch")
        return full,torch.stack(((part==shard).all(),torch.isfinite(full).all()))
    full,flags=_audit_piece57(self,"tv72",(hidden,local),check,weights)
    if flags.shape!=(2,) or not all(flags.tolist()):
        raise RuntimeError("TV40 local projection mismatch")
    return full.clone()


def _audit_piece57(self, name, tensors, fn, weights):
    # Reference paths own their inputs. No live graph output is bound into
    # a diagnostic graph, and the MTP generation invalidates every site.
    if tensors[0].device.type!="npu":
        return fn(*tensors)
    generation=self._cached[0]
    state=getattr(self,"_audit57",None)
    if state is None or state[0]!=generation:
        self._audit57=state=(generation,{})
    key=(name,tuple((tuple(t.shape),t.dtype,t.device) for t in tensors))
    signature=(self.catalog.version,self.tp_rank,self.expert_group.rank,
               self.text.eps,self.text.hc_streams,self.text.hc_rank,self.text.top_k,self.text.norm_topk_prob,
               tuple((t.data_ptr(),t.shape,t.stride(),t.device,t.dtype) for t in weights))
    entry=state[1].get(key)
    if entry is None:
        state[1][key]=(signature,weights)
    elif entry[0]!=signature or any(a is not b for a,b in zip(weights,entry[1],strict=True)):
        raise RuntimeError("DP57 stale audit binding")
    return self._draft_piece("audit57_"+name,tensors,fn)


def _hc_weights57(layer,branch):
    return tuple(layer[branch+"_hyper_connection."+k+".weight"] for k in
                 ("hc_norm","input_mix_weight_up","input_mix_weight_down","block_inject_weight"))


def _compact39(x, gate_up, down, probs, rows, routes, selected):
    import torch.nn.functional as F
    flat_rows, flat_routes = rows, routes
    weights = probs.flatten().index_select(0, selected) if rows.numel() else None
    if not flat_rows.numel():
        return x.new_zeros(x.shape)
    inputs = x.index_select(0, flat_rows)
    gu = gate_up.index_select(0, flat_routes)
    mixed = torch.bmm(inputs.unsqueeze(1), gu.transpose(1, 2)).squeeze(1)
    left, right = mixed.chunk(2, dim=-1)
    mid = F.silu(left) * right
    output = torch.bmm(mid.unsqueeze(1), down.index_select(0, flat_routes).transpose(1, 2)).squeeze(1)
    output = output * weights.to(output.dtype).unsqueeze(-1)
    result = x.new_zeros(x.shape)
    return result.index_add(0, flat_rows, output)


def _pair39(self, layer, both):
    # Generate both independent reference routes, ignoring the dispatched IDs.
    gate_up,down=layer['mlp.experts.gate_up'],layer['mlp.experts.down']
    bank=(layer['mlp.gate.weight'],layer['mlp.shared_expert.gate_proj.weight'],
          layer['mlp.shared_expert.up_proj.weight'],layer['mlp.shared_expert.down_proj.weight'],
          layer['mlp.shared_expert_gate.weight'])
    def fixed57(a,b):
        routes=[self.catalog.call('qwen4exp.route@1',{'hidden':self.text.hidden,'experts':self.text.experts},
                x,bank[0],self.text.top_k,self.text.norm_topk_prob) for x in (a,b)]
        shared=[self.catalog.call('qwen4exp.shared_float@1',{'hidden':self.text.hidden},x,*bank[1:])
                for x in (a,b)]
        return (*routes[0],*routes[1],*shared)
    pair=_audit_piece57(self,"pair",both,fixed57,bank)
    routes=(pair[:2],pair[2:4])
    host=torch.stack([r[0] for r in routes]).cpu().tolist()
    plans=[]
    for domain in host:
        rows,local,slots=[],[],[]
        for i,row in enumerate(domain):
            for j,e in enumerate(row):
                k=e-self.expert_start
                if 0<=k<gate_up.shape[0]:
                    rows.append(i)
                    local.append(k)
                    slots.append(i*len(row)+j)
        plans.append((rows,local,slots))
    # Flat row-major indices preserve the original boolean mask traversal.
    sizes=[len(p[0]) for p in plans]
    indices=None
    if sum(sizes):
        indices=torch.tensor([a+b for a,b in zip(*plans,strict=True)],device=both[0].device,dtype=torch.long)
    for d,x in enumerate(both):
        if sizes[d]:
            offset=sizes[0] if d else 0
            part=indices[:,offset:offset+sizes[d]]
            local=_compact39(x,gate_up,down,routes[d][1],*part.unbind(0))
        else:
            local=x.new_zeros(x.shape)
        shared=pair[4+d]
        yield local,shared


def _mtp24_audit(self,layer,out,step,inputs,expected53=None):
    import torch.distributed as dist
    import json,time
    begin39=time.perf_counter_ns()
    block,_,_,merged,routed,shared,ids,p,ends,finite=out
    n=block.size(0)
    rank=self.expert_group.rank
    group=self.expert_group.device_group
    # All ranks complete the same collective sequence before deciding on acceptance.
    def oracle57(state,attn,injection,x):
        hc=self._mix(self._combine(state,attn,injection),layer,'mlp')
        route=self.catalog.call('qwen4exp.route@1',{'hidden':self.text.hidden,'experts':self.text.experts},
               x,layer['mlp.gate.weight'],self.text.top_k,self.text.norm_topk_prob)
        return (*hc,*route)
    *hc,ids0,p0=_audit_piece57(self,"hc",(*inputs,block),oracle57,
                               (*_hc_weights57(layer,"mlp"),layer['mlp.gate.weight']))
    checks=[(t==u).all() for t,u in zip(hc,out[:3],strict=True)]
    if block.shape!=merged.shape or block.dtype!=merged.dtype:
        raise RuntimeError('DP39 unexpected HC input or merged layout')
    for t in (torch.cat((block,merged),dim=1),ids.int(),p.float()):
        buf=t.new_empty((8*n,*t.shape[1:]))
        dist.all_gather_into_tensor(buf,t.contiguous(),group=group)
        buf=buf.view(8,*t.shape)
        checks.extend((buf[j:j+4]==buf[j:j+1]).all() for j in (0,4))
        if t.dtype==torch.int32:both_ids=buf[::4].clone()
        if t.shape[1]==2*block.shape[1]:
            both=tuple(buf[j,:,:block.shape[1]].contiguous() for j in (0,4))
    bad=False
    for domain,(local,shared0) in enumerate(_pair39(self,layer,both)):
        if step<=8 or 40<=step<=42:
            original=self.layer.moe.forward(both[domain],layer,group=self.expert_group,
                    expert_start=self.expert_start,local_only=True)
            bad |= any(t.dtype!=u.dtype or not torch.equal(t,u)
                       for t,u in zip((local,shared0),original,strict=True))
        ref0=self.expert_group.reduce(local.float())
        if domain==rank//4:ref,shared_ref=ref0,shared0
    reference=(ref+shared_ref).to(block.dtype)
    checks.append((ids.long()==ids0.long()).all())
    checks.extend(((p==p0).all(),(shared==shared_ref).all(),
        (self._dp53[3]==layer['mlp.gate.weight'].float()).all(),
        (merged==(routed.float()+shared_ref).to(block.dtype)).all()))
    if expected53 is not None:
        checks.append((inputs[-1]==expected53).all())
    h,ends39,test=torch.cat((both_ids.flatten().long(),ends.flatten().long(),
        torch.stack(checks).long())).cpu().split([both_ids.numel(),ends.numel(),len(checks)])
    bad |= not bool(test.all())
    h=h.reshape(2*n,-1)
    bad |= bool(((h<0)|(h>=512)).any())
    bad |= bool((h.sort(1).values.diff(dim=1)==0).any())
    expected=torch.bincount(h.clamp(0,511).flatten(),minlength=512)[rank*64:rank*64+64].cumsum(0)
    bad |= not torch.equal(ends39,expected)
    record=dict(rank=rank,step=step,n=n,local=int(ends39[-1]))
    comparisons=[('prob',p,p0),('shared',shared,shared_ref),('routed',routed,ref.bfloat16()),('merged',merged,reference)]
    values=[t for _,a,b in comparisons for t in (a,b)]
    cpu=torch.cat([t.float().reshape(-1) for t in values]).cpu().split([t.numel() for t in values])
    for i,(name,u,v) in enumerate(comparisons):
        a,b=cpu[i*2].reshape(u.shape),cpu[i*2+1].reshape(v.shape)
        if step<=8:
            bad |= not torch.equal(u.float().cpu(),a) or not torch.equal(v.float().cpu(),b)
        d=(a-b).abs()
        bad |= not bool(torch.isfinite(d).all())
        record[name]=dict(neq=int(d.ne(0).sum()),total=d.numel(),maximum=float(d.max()),rel=float(d.norm()/b.norm().clamp_min(1e-12)))
    record["check_us39"]=(time.perf_counter_ns()-begin39)//1000
    flag=torch.tensor([int(bad)],device=block.device,dtype=torch.int32)
    dist.all_reduce(flag,group=group)
    if flag.item():raise RuntimeError(f'MTP24 invalid routing, replica or nonfinite {rank=} {n=} {step=}')
    print('MTP24_CHECK',json.dumps(record,separators=(',',':')),flush=True)


def _draft25_bind(self,n,tag,layer,mtp,head,frozen):
    # These are all persistent graph inputs. Keep strong references until a new generation.
    def signature(t):
        return t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype,t.device
    if not hasattr(self,'_d25_bind') or self._d25_bind[0]!=self._cached[0]:
        self._d25_bind=(self._cached[0],{})
    sites=self._d25_bind[1]
    key=n,tag
    permanent=(*frozen,head,layer['self_attn.o_proj.weight'],layer['mlp.experts.gate_up'],layer['mlp.experts.down'])
    state=(self.tp_rank,self.expert_group.rank,self._mc2_name,self.catalog.version,
           tuple(signature(t) for t in permanent))
    if key not in sites:
        sites[key]=(state,layer,mtp,self.tp_group,self.expert_group.device_group,permanent)
    prev,l,m,tp,ep,refs=sites[key]
    if (state!=prev or l is not layer or m is not mtp or tp is not self.tp_group
            or ep is not self.expert_group.device_group):
        raise RuntimeError('DRAFT25 stale graph weight, group or KV binding')

def _draft25_head(self,packed):
    import torch.distributed as dist
    pairs=packed.new_empty((4,2))
    dist.all_gather_into_tensor(pairs,packed.contiguous(),group=self.tp_group)
    return _mtp_select(pairs)

def _draft25(self,before,injection,attn,last,layer,mtp,head,n,offset,checks24,before_moe,after_moe,defer53=False):
    full=isinstance(attn,tuple)
    if full:
        dynamic,frozen,tail,iq,pools,lengths,meta,*extra=attn
        qsa=self.layer.qsa
        tag='row_tail' if tail else 'row_full'
        if extra:
            rope,write=extra[0]
            tag='li27_done' if tail else 'li27_open'
    else:
        dynamic,frozen,tag=(attn,),(),'head'
    _draft25_bind(self,n,tag,layer,mtp,head,frozen)
    def fused(state,inject,idx,*inputs):
        if defer53:
            side53=self._dp53[5]
            main53=torch.npu.current_stream()
            if main53==side53:raise RuntimeError('DP53 input stream alias')
            side53.wait_stream(main53)
            with torch.npu.stream(side53):
                inject=torch.nn.functional.linear(inject,self._dp53[2][5])
        aux=()
        if full:
            if extra:
                attended,flat,groups,table,ok,meta58=_native27(qsa,inputs,frozen,rope,layer,tail,write)
            else:
                attended,flat=qsa._row_graph_eager(*inputs,*frozen,tail)
            joined=qsa._tp4_gather(flat)
            result=qsa.kernels('decode','qwen4exp.project@1')(
                joined,[layer['self_attn.o_proj.weight']],[layer.get('self_attn.o_proj.weight_scale')],[self.text.hidden])[0]
            aux=(attended,flat,joined,result)
        else:
            result=inputs[0]
        if defer53:
            main53.wait_stream(side53)
        out=(before_moe(state,result,inject,(attended,flat,*ok)) if full and extra
             else before_moe(state,result,inject))
        packed,selected,local=after_moe(out[1],out[3],out[2],idx)
        token=_draft25_head(self,packed)
        if full and extra:
            aux+=(groups,table,*ok,*meta58)
        return (token,selected,local,packed,*out,*aux,inject)
    values=self._draft_piece('mtp25_'+tag,(before,injection,last,*dynamic),fused)
    token,selected,local,packed=values[:4]
    out=values[4:14]
    checks24[n]+=1
    count=checks24[n]
    borrowed26=_mtp26_draft(self,n,out[-1])
    if full:
        if qsa.metadata is not meta:
            raise RuntimeError('DRAFT25 changed metadata during replay')
        attended,flat,joined,projected=values[14:18]
        if not hasattr(self,'_d25_rows'):self._d25_rows={}
        key=(self._cached[0],n,tag)
        self._d25_rows[key]=k=self._d25_rows.get(key,0)+1
        if extra:
            if write and (k<=4 or 40<=k<=42 or k%128==0):
                if not all(torch.equal(p.index_select(0,meta.token_slots),t) for p,t in zip(pools[:3],dynamic[5:8],strict=True)):
                    raise RuntimeError('DRAFT27 stale KV')
            _audit27(self,meta,dynamic,pools,layer,rope,write,tail,*values[18:20],attended,flat,k,lengths)
        elif k<=4 or 40<=k<=42:
            q,gate=dynamic[:2]
            ref=qsa._select_sparse(dict(q=q,index_q=iq),meta,lengths,pools,self.text.indexer_budget)
            gate_ref=(qsa.kernels('decode',qsa.GATE)(ref.flatten(1),gate.flatten(1))
                      if qsa.gate_fused else ref.flatten(1)*gate.flatten(1).sigmoid())
            if not torch.equal(attended,ref) or not torch.equal(flat,gate_ref):
                raise RuntimeError('DRAFT25 row attention mismatch')
            if k>=4:print('ROWGRAPH_CHECKED',self.draft_layer,n,tail,k,flush=True)
        if count<=4 or 40<=count<=42:
            clean=qsa._tp4_gather(flat)
            expected=qsa.kernels('decode','qwen4exp.project@1')(
                clean,[layer['self_attn.o_proj.weight']],[layer.get('self_attn.o_proj.weight_scale')],[self.text.hidden])[0]
            if not torch.equal(joined,clean) or not torch.equal(projected,expected):
                raise RuntimeError('DRAFT25 projected attention mismatch')
    else:
        projected=attn
    if count<=8 or 40<=count<=42 or count%128==0:
        if defer53:
            expect53=torch.nn.functional.linear(injection,layer['attn_hyper_connection.block_inject_weight.weight'])
        _mtp24_audit(self,layer,out,count,(before,projected,values[-1]),expect53 if defer53 else None)
        if full and extra:
            _audit58(self,dynamic,frozen,values,last)
            print('MTP39_MATCH',self.expert_group.rank,n,count,flush=True)
            print('DP58_MATCH',self.expert_group.rank,n,count,flush=True)
            legal70,mapped70=values[20:22]
            if count==1:
                inputs70=(attended,flat,legal70,mapped70,out[4],out[5])
                for j70,t70 in enumerate(inputs70):
                    changed70=t70.clone()
                    changed70.view(-1)[-1]=False if j70 in (2,3) else float('inf')
                    probe70=(*inputs70[:j70],changed70,*inputs70[j70+1:])
                    if bool(qsa._finish70(*probe70[4:],probe70[:4])[1]):
                        raise RuntimeError('MX70 invalid draft accepted')
            print('MX70_MATCH',self.expert_group.rank,n,count,flush=True)
            if defer53:print('DP53_MATCH',self.expert_group.rank,n,count,flush=True)
            print('MT77_MATCH',self.expert_group.rank,n,count,int(self._pack38[4][3][4]),flush=True)
    if count<=8 or 40<=count<=42:
        check=self._combine(out[1],out[3],out[2])[last]
        logits=self._logits(check,mtp,mtp=True)
        expected=logits[:,offset:offset+local.shape[1]]
        if (not torch.equal(selected,check) or not torch.equal(expected,local)
                or not torch.equal(packed,_mtp_pack(expected,offset))
                or not torch.equal(logits.argmax(dim=-1),token)):
            raise RuntimeError('DRAFT25 TP4 token or state mismatch')
        if count>=8:
            print('MTP_VOCAB_EXACT',n,count,logits.size(1),flush=True)
            print('DRAFT25_CHECK',self.expert_group.rank,n,count,tag,flush=True)
    if borrowed26:
        # Only Speculative.decode holds this lease. Its input graph consumes
        # the prior outputs before the producer can replay on this stream.
        return token,selected
    return token.clone(),selected.clone()

def _native27(qsa,args,frozen,rope,w,done,write):
    q,gate,iq,pos,rows,*rest=args
    req,*pools=frozen
    n=q.shape[0]
    if write:
        k,v,ik,slots,axes,*ends=rest
        qsa.kernels("decode",qsa.CACHE_UPDATE)(
            q,k,v,iq,ik,pools,req,slots,rows,pos,
            index_q_norm=w["self_attn.indexer.q_layernorm.weight"],
            index_k_norm=w["self_attn.indexer.k_layernorm.weight"],eps=qsa.text.eps,
            rope=dict(rope,_rope16_starts=axes,_draft59=done and n in (1,4)),rotary_dim_source=256,compress=4,budget=512,
            group_ends=ends[0] if done else pos[:0])
    k,v=(t.view(-1,128,1,256) for t in pools[:2])
    c=pools[3].view(-1,32,1,128)
    if k.shape!=v.shape or c.shape[0]!=k.shape[0]:
        raise RuntimeError("DRAFT27 invalid cache geometry")
    table,mapped,zero,bounds,nq,end=qsa._pages58(pos,rows,req,k)
    groups,attended,flat,legal,raw=qsa._li27(iq,q,gate,table,zero,bounds,nq,end,c,k,v,True,dp58=True)
    return attended,flat,groups,table,(legal,mapped),(zero,bounds,nq,end,raw)

def _audit58(self,dynamic,frozen,values,last):
    q,_,_,pos,rows=dynamic[:5]
    req=frozen[0]
    k=frozen[1].view(-1,128,1,256)
    n=q.shape[0]
    limit63=k.shape[0]
    def check(pos,rows,raw,req,last72,state,inject,merged,routed,shared,finite,
              selected,attended,flat,*got):
        pos=pos.int()
        end=pos[-1:]+1
        cols=torch.arange(128,device=pos.device,dtype=torch.long)*128
        valid=cols<end
        idx=rows[:1].long()*req.shape[1]+torch.where(valid,cols,0)
        first=req.view(-1).index_select(0,idx).long()
        pages=first//128
        mapped=(pages>=0)&(pages<limit63)&((first%128)==0)
        table=torch.where(valid & mapped,pages,0).int().view(1,128)
        bounds=torch.stack((pos,end.expand_as(pos)),1).contiguous()
        nq=torch.full((1,),n,dtype=torch.int32,device=pos.device)
        legal=(raw>=0)&(raw<((bounds[:,:1]+1)//4))
        groups=torch.where(legal,raw,0)
        expected=(groups,table,legal,mapped,torch.zeros_like(pos),bounds,nq,end)
        for i,(a,b) in enumerate(zip(expected,got,strict=True)):
            if a.shape!=b.shape or a.dtype!=b.dtype:
                raise RuntimeError(f"DP63 invalid draft metadata layout {i}")
        flags=[(a==b).all() for a,b in zip(expected,got,strict=True)]
        expected39=self._combine(state,merged,inject)[last72]
        if expected39.shape!=selected.shape or expected39.dtype!=selected.dtype:
            raise RuntimeError('MTP39 draft residual mismatch')
        legal70,mapped70=got[2:4]
        merged70=(routed.float()+shared).to(dtype72)
        expected70=(legal70.all() & mapped70.all() & torch.isfinite(attended).all()
                    & torch.isfinite(flat).all() & torch.isfinite(merged70).all())
        if merged70.dtype!=merged.dtype or merged70.shape!=merged.shape or expected70.shape!=finite.shape:
            raise RuntimeError('MX70 mismatch in merged draft or finite checks')
        flags.extend(((expected39==selected).all(),(merged70==merged).all(),
                      (expected70==finite).all(),expected70))
        return (torch.stack(flags),)
    # The original inputs are copied afresh on each audited replay. Include
    # the HC output dtype in the key even when the merged dtype is unchanged.
    dtype72=values[4].dtype
    got=values[18:26]
    args=(pos,rows,values[26],req,last,*values[5:10],values[13],values[1],*values[14:16],*got)
    flags,=_audit_piece57(self,"meta72_"+str(limit63)+"_"+str(dtype72),args,check,())
    if flags.shape!=(12,):
        raise RuntimeError("DP72 invalid receipt")
    bits=flags.tolist()
    if not bits[8]:
        raise RuntimeError('MTP39 draft residual mismatch')
    if not all(bits[:8]):
        raise RuntimeError("DP63 invalid draft metadata")
    if not all(bits[9:]):
        raise RuntimeError('MX70 mismatch in merged draft or finite checks')


def _audit27(self,meta,dynamic,pools,w,rope,write,done,groups,table,attended,flat,count,lengths):
    qsa=self.layer.qsa
    q,gate,iq,pos,rows,*rest=dynamic
    n=q.shape[0]
    end=lengths[-1]
    row=meta.layout[0]['row']
    if write and done and getattr(qsa,'_cache_checked',0)<48:
        k,v,ik,slots,axes,ends=rest
        ids=slots.index_select(0,ends.long()).long()//4
        saved=pools[3].index_select(0,ids).clone()
        qsa.kernels("decode",qsa.CACHE_UPDATE)(
            q,k,v,iq,ik,pools,meta.req_to_token,slots,rows,pos,
            index_q_norm=w["self_attn.indexer.q_layernorm.weight"],
            index_k_norm=w["self_attn.indexer.k_layernorm.weight"],eps=qsa.text.eps,
            rope=rope,rotary_dim_source=256,compress=4,budget=512,
            layout=meta.layout,group_ends=ends)
        if not torch.equal(saved,pools[3].index_select(0,ids)) or not bool(torch.isfinite(saved).all()):
            raise RuntimeError("DRAFT27 compression mismatch")
        qsa._cache_checked=getattr(qsa,'_cache_checked',0)+1
        if n in (1,4) and ends.shape==(1,):
            qsa._de59_checked=getattr(qsa,"_de59_checked",0)+1
            if qsa._de59_checked==48:
                print("DE59_MATCH",self.expert_group.rank,48,flush=True)
        if qsa._cache_checked==48:print("COMPRESS_MATCH",self.draft_layer,flush=True)
    if not (count<=4 or 40<=count<=42 or count%128==0):return
    import json
    logical=torch.arange(end)
    pages=table[0].cpu().long()
    physical=meta.req_to_token[row,:end].cpu().long()
    if (not torch.equal(pages[logical//128]*128+logical%128,physical)
            or not torch.equal(pos.cpu().long(),logical[-n:])
            or not torch.equal(rows.cpu().long(),torch.full((n,),row))
            or not torch.equal(meta.token_slots.cpu().long(),physical[-n:])):
        raise RuntimeError("DRAFT27 invalid page map")
    actual=groups.cpu().long().sort(1).values
    if bool((actual[:,1:]==actual[:,:-1]).any()):raise RuntimeError("DRAFT27 duplicate selection")
    g=end//4
    ids=meta.req_to_token[row,:end:4].contiguous().long()//4
    keys=pools[3].index_select(0,ids[:g]).float().unsqueeze(0).expand(n,-1,-1)
    scores=torch.einsum("rhd,rgd->rhg",iq.float(),keys).clamp_min(0).sum(1)
    invalid=torch.arange(g,device=q.device)[None,:]>=(pos[:,None]+1)//4
    exact=scores.masked_fill(invalid,float("-inf")).topk(512,dim=-1).indices.cpu()
    overlap=[int(torch.isin(a,b).sum()) for a,b in zip(actual,exact,strict=True)]
    ref=qsa._select_sparse(dict(q=q,index_q=iq),meta,lengths,pools,512)
    diff=(attended.float()-ref.float()).abs()
    gated=(qsa.kernels('decode',qsa.GATE)(attended.flatten(1),gate.flatten(1))
           if qsa.gate_fused else attended.flatten(1)*gate.flatten(1).sigmoid())
    if not bool(torch.isfinite(diff).all()) or not torch.equal(gated,flat):
        raise RuntimeError("DRAFT27 attention diagnostic")
    print("DRAFT27_CHECK",json.dumps(dict(rank=self.expert_group.rank,n=n,count=count,end=end,
          write=write,done=done,overlap=overlap,relative=float(diff.norm()/ref.float().norm().clamp_min(1e-8)),
          maximum=float(diff.max()),changed=int((diff!=0).sum()))),flush=True)


def _mtp26_draft(self,n,finite):
    pending=getattr(self,'_mtp26_pending',None)
    if pending is None:
        if not finite.item():raise RuntimeError('MTP24 nonfinite draft')
        return False
    generation,flags=pending
    if generation is None:
        self._mtp26_pending=(self._cached[0],flags)
    elif generation!=self._cached[0]:
        raise RuntimeError('MTP26 changed weight generation')
    if n==1 and len(flags)<2:
        # A second replay of this same graph can immediately overwrite finite.
        flags.append(finite.clone())
    elif n==4 and len(flags)==3:
        # The first two inputs have already passed the target entry gate.
        stage71=getattr(self,"_stage71",None)
        if stage71 is not None:
            self._stage71=None
            if stage71(finite):
                # The executor owns the final validation until Step.end.
                return True
        if not finite.item():raise RuntimeError('MTP26 nonfinite extend')
        flags.append(True)
    else:
        raise RuntimeError('MTP26 invalid draft order')
    return True

def _mtp26_guard(self,input_ids):
    image=(input_ids==self.cfg.image_token).any()
    pending=getattr(self,'_mtp26_pending',None)
    if pending is None:
        return bool(image)
    generation,flags=pending
    if not flags:
        # Non-specialized fallback retains its original validation.
        return bool(image)
    if len(flags)!=2 or generation!=self._cached[0] or input_ids.numel()!=4:
        raise RuntimeError('MTP26 incomplete chain or stale generation')
    # A single read replaces the existing image check, before target state writes.
    if bool(image | (~flags[0]) | (~flags[1])):
        if bool(image):return True
        raise RuntimeError('MTP26 nonfinite chain')
    flags.append(True)
    return False


def _early71(self,ids):
    tx=getattr(self,"_mtp26_pending",None)
    if tx is None or not tx[1] or ids.device.type!="npu" or torch.npu.is_current_stream_capturing():
        return None
    generation,flags=tx
    if len(flags)!=2 or generation!=self._cached[0] or ids.numel()!=4:
        raise RuntimeError("DP71 stale target binding")
    if not ids.is_contiguous() or ids.dtype not in (torch.int32,torch.int64):
        return None
    if any(v.numel()!=1 or v.dtype!=torch.bool or v.device!=ids.device for v in flags):
        raise RuntimeError("DP71 invalid finite receipt")
    from .hc38 import guard71
    status=guard71(ids,*flags,self.cfg.image_token)
    host=torch.empty((1,),dtype=torch.int32,pin_memory=True)
    event=torch.npu.Event()
    host.copy_(status,non_blocking=True)
    event.record()
    return tx,ids,status,host,event

def _retire71(self,ids,ticket):
    if ticket is None:return _mtp26_guard(self,ids)
    tx,source,status,host,event=ticket
    if (tx is not self._mtp26_pending or ids is not source or len(tx[1])!=2
            or tx[0]!=self._cached[0]):
        raise RuntimeError("DP71 stale transaction")
    event.synchronize()
    code=int(host[0])
    step=getattr(self,"_mtp26_steps",0)+1
    if step<=8 or step in (40,41,42) or step%128==0 or code!=0:
        ref=int(bool((ids==self.cfg.image_token).any()))+2*int(not bool(tx[1][0]))+4*int(not bool(tx[1][1]))
        if ref!=code:raise RuntimeError("DP71 guard disagrees")
        print("DP71_MATCH",self.expert_group.rank,step,flush=True)
    if code&1:return True
    if code:raise RuntimeError("MTP26 nonfinite chain")
    tx[1].append(True)
    return False
