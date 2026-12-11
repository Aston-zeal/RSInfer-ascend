"""Bind a layer's indexed Qwen4Exp router, W8A8 experts and floating shared MLP."""

from importlib import import_module
from types import SimpleNamespace

import torch

w8a8 = import_module("kernels.w8a8.expert_abi")


class W8A8Experts:
    """Callable MLP for a post-attention block, using layer-relative checkpoint names."""

    def __init__(
        self,
        catalog,
        text,
        names,
        read_weight,
        *,
        device,
        rank=0,
        world_size=1,
        group=None,
    ):
        self.catalog = catalog
        self.cfg = SimpleNamespace(
            **{
                k: text[k]
                for k in (
                    "hidden_size",
                    "num_experts",
                    "num_experts_per_tok",
                    "moe_intermediate_size",
                    "shared_expert_intermediate_size",
                )
            },
            norm_topk_prob=text.get("norm_topk_prob", True),
            shared_expert_fp32=True,
        )
        experts = self.cfg.num_experts
        if not 0 <= rank < world_size <= experts or (world_size > 1) != (
            group is not None
        ):
            raise ValueError(
                "inconsistent expert-parallel rank, size or reduction group"
            )
        self.start = experts * rank // world_size
        stop = experts * (rank + 1) // world_size
        self.group = group
        # The qwen38 ABI expects fully qualified MLP tensor keys while mapping HF slices.
        prefix = "layer."
        declarations = w8a8.declarations(
            self.cfg, "f32", prefix + "mlp.", stop - self.start
        )
        banks = {
            d.name: torch.empty(
                d.shape,
                dtype={"f32": torch.float32, "i8": torch.int8}[d.format],
                device=device,
            )
            for d in declarations
        }
        touched, direct = {}, set()
        for name in names:
            if not name.startswith("mlp."):
                continue
            full = prefix + name
            match = w8a8.EXPERT_KEY.fullmatch(full)
            if match and not self.start <= int(match.group(2)) < stop:
                if int(match.group(2)) >= experts:
                    raise ValueError(f"unexpected expert index: {name}")
                continue
            value = read_weight(name)
            if w8a8.load_expert(full, value, banks, touched, self.start):
                continue
            if (
                full not in banks
                or not value.is_floating_point()
                or value.shape != banks[full].shape
            ):
                raise ValueError(f"unsupported expert checkpoint tensor: {name}")
            banks[full].copy_(value)
            direct.add(full)
        for name, bank in banks.items():
            expected = len(bank) * (2 if name.endswith(".experts.gate_up") else 1)
            if name not in direct and len(touched.get(name, ())) != expected:
                raise ValueError(f"incomplete expert bank: {name}")
        self.weights = {k.removeprefix(prefix): v for k, v in banks.items()}

    def __call__(self, x):
        return w8a8.forward(
            self.catalog, self.cfg, x.float(), self.weights, self.group, self.start
        )
