# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``core.state.weights``: the weights of a worker (``state.weights@1``, stage2-contract.md §7).

Adapted from SGLang's model loading (``DefaultModelLoader``, ``DummyModelLoader``,
srt/model_loader/weight_utils.py, e838360; LICENSE.sglang). SGLang's parameters live in the
model; here they live in this state unit, so a reload of the model keeps them. The model declares
its parameters and registers its ``load_weights`` (the stacked-parameter mapping); ``load`` feeds
it ``safetensors_weights_iterator`` over the checkpoint, or fills dummy weights
(``initialize_dummy_weights``). ``refit`` loads a checkpoint again into the same tensors.

Asleep (``holder.sleep``), the declared tensors are on the meta device: they have shapes and no
memory, nothing is loaded, and nothing may run on them (the scheduler refuses requests, and
``core.plan`` records no graph). Waking reloads this unit, which loads the checkpoint again, as
vLLM's level-2 sleep does; contents a ``refit`` put there are gone then.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import Any

import safetensors
import torch

from core.contracts.model import WeightDecl, WeightLoader
from unit.runtime.registry import Registry


META_DTYPES = MappingProxyType({"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "f64": torch.float64,
                                "i8": torch.int8, "u8": torch.uint8, "i32": torch.int32, "i64": torch.int64})


def checkpoint_shards(path: str, wants: Callable[[str], bool] | None = None) -> dict[str, list[str] | None]:
    """Resolve authoritative HF weight-map entries; unindexed checkpoints use shard headers."""
    if os.path.isfile(path):
        return {path: None}
    index = Path(path) / "model.safetensors.index.json"
    if index.exists():
        manifest = json.loads(index.read_bytes())
        mapping = manifest.get("weight_map") if isinstance(manifest, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"missing or empty weight_map in {index}")
        selected: dict[str, list[str]] = {}
        for name, shard in mapping.items():
            if (not name or not isinstance(shard, str) or not shard.endswith(".safetensors")
                    or PureWindowsPath(shard).anchor or ".." in PureWindowsPath(shard).parts):
                raise ValueError(f"invalid tensor or shard path in {index}: {name!r} -> {shard!r}")
            if wants is None or wants(name):
                selected.setdefault(os.path.join(path, shard), []).append(name)
        for filename in selected:
            if not os.path.isfile(filename):
                raise FileNotFoundError(f"{index} references missing shard {filename}")
        return dict(selected)
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    files = [f for f in files if not f.endswith("consolidated.safetensors")] or files
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    return dict.fromkeys(files)


def safetensors_files(path: str) -> list[str]:
    """Return the shard list for package callers that manage their own tensor selection."""
    return list(checkpoint_shards(path))


def safetensors_weights_iterator(hf_weights_files: str | Sequence[str], wants: Callable[[str], bool] | None = None,
                                 rows: Callable[[str], tuple[int, int] | None] | None = None
                                 ) -> Iterator[tuple[str, torch.Tensor]]:
    """Read selected tensors and optional row slices. An indexed shard must contain its assigned keys."""
    shards = (checkpoint_shards(hf_weights_files, wants) if isinstance(hf_weights_files, str)
              else dict.fromkeys(hf_weights_files))
    for st_file, names in shards.items():
        with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:  # pyright: ignore[reportUnknownMemberType]
            keys = f.keys()
            if names is not None:
                missing = set(names).difference(keys)
                if missing:
                    raise ValueError(f"indexed weights missing from {st_file}: {sorted(missing)[:8]}")
            for name in names if names is not None else keys:
                if names is None and wants is not None and not wants(name):
                    continue
                part = rows(name) if rows is not None else None
                if part is None:
                    yield name, f.get_tensor(name)
                    continue
                try:
                    yield name, f.get_slice(name)[part[0]:part[1]]  # pyright: ignore[reportUnknownMemberType]
                except Exception:  # noqa: BLE001 - a dtype the slices do not read: the whole tensor, cut here
                    yield name, f.get_tensor(name)[part[0]:part[1]]


def initialize_dummy_weights(params: Mapping[str, torch.Tensor], low: float = -1e-3, high: float = 1e-3,
                             seed: int = 1234) -> None:
    """Values in ``[low, high)`` from one seed per parameter, so they depend only on its size and
    dtype, not on the order or the partitioning."""
    for param in params.values():
        if torch.is_floating_point(param):
            generator = torch.Generator(device=param.device)
            generator.manual_seed(seed)
            if torch.finfo(param.dtype).bits < 16:
                tmp_param = param.to(torch.float16).uniform_(low, high, generator=generator)
                param.copy_(tmp_param.to(param.dtype))
            else:
                param.uniform_(low, high, generator=generator)


@dataclass(frozen=True)
class Views:
    """``Binding``: the declared tensors under a prefix, with the prefix taken off."""

    store: WeightStore
    prefix: str

    @property
    def generation(self) -> int:
        return self.store.generation

    def buffers(self) -> Mapping[str, torch.Tensor]:
        p = self.prefix
        return {name[len(p):]: t for name, t in self.store.tensors.items() if name.startswith(p)}


@dataclass
class WeightStore:
    """``state.weights@1``."""

    platform: Any
    path: str
    seed: int
    decls: dict[str, WeightDecl] = field(default_factory=dict[str, WeightDecl])
    tensors: dict[str, torch.Tensor] = field(default_factory=dict[str, torch.Tensor])
    buffers_: dict[str, Any] = field(default_factory=dict[str, Any])
    filled: set[str] = field(default_factory=set[str])
    loaders: Registry[WeightLoader] = field(default_factory=lambda: Registry[WeightLoader]("weights.loaders"))
    generation: int = 0
    loads: int = 0
    fills: int = 0
    """How many times the contents were written (``fill``), a refit's abort too; unlike ``loads`` never
    put back. What a model derives from the contents in place (a row order, where EPLB put an
    expert) is derived again when it changes."""
    loaded_from: str = ""
    source: str = ""
    """What ``fill`` last read: a checkpoint path, or ``""`` for the dummy weights."""
    asleep: bool = False
    """``holder.sleep``: declared tensors take no memory (the meta device), and nothing is loaded."""

    @property
    def version(self) -> str:
        """Which contents: ``"<n>:<path>"`` after the ``n``-th load, ``"<n>:dummy:<seed>"`` for dummy ones."""
        return f"{self.loads}:{self.loaded_from}" if self.loads else ""

    def declare(self, decls: Sequence[WeightDecl], *,
                allocate: Callable[[WeightDecl], torch.Tensor | None] | None = None) -> None:
        """A model may supply storage for weights shared over a device group; refit writes it in place."""
        moved = False
        existing = bool(self.decls)
        decls = [d for d in decls if self.decls.get(d.name) != d]
        for d in decls:
            self.tensors.pop(d.name, None)
            self.decls.pop(d.name, None)
            self.filled.discard(d.name)
            if d.name in self.buffers_:
                self.platform.free(self.buffers_.pop(d.name))
                moved = True
        if decls and not self.asleep:
            # As the state stores do: memory freed before (this store's, or that of the instances a
            # change unloaded) stays in PyTorch's cache, and these allocations would be cut out of
            # its blocks. A rollback after a failed reload then had the old weights pin the blocks
            # the failed attempt freed, and the old state pools no longer fit
            # (doc/framework-bugs/2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md).
            torch.cuda.empty_cache()
        for d in decls:
            moved |= existing
            if self.asleep:
                self.tensors[d.name] = torch.empty(d.shape, dtype=META_DTYPES[d.format], device="meta")
            elif allocate is not None and (tensor := allocate(d)) is not None:
                self.tensors[d.name] = tensor
            else:
                buf = self.platform.alloc(0, 0, shape=d.shape, dtype=d.format)
                self.buffers_[d.name], self.tensors[d.name] = buf, self.platform.tensor(buf)
            self.decls[d.name] = d
            self.filled.discard(d.name)
        self.generation += moved

    def register(self, loader: WeightLoader) -> Callable[[], None]:
        return self.loaders.register(loader)

    def load(self) -> None:
        if self.asleep or set(self.decls) <= self.filled:
            return
        self.fill(self.path)

    def fill(self, path: str) -> None:
        """Every declared tensor from the checkpoint at ``path``, or dummy weights for ``""``."""
        if self.asleep:
            raise RuntimeError("the weights are asleep (holder.sleep): wake the engine first")
        if path:
            loaders = self.loaders.items()
            if len(loaders) != 1:
                raise RuntimeError(f"weights need exactly one registered loader, got {len(loaders)}")
            # Optional SelectiveWeightLoader hooks on the loader owner (``wants_weight`` / ``weight_rows``)
            # allow models to filter checkpoint tensors or slice sharded tables before reading.
            owner = getattr(loaders[0], "__self__", None)
            wants, rows = getattr(owner, "wants_weight", None), getattr(owner, "weight_rows", None)
            loaded = loaders[0](safetensors_weights_iterator(path, wants, rows), self.tensors)
            missing = sorted(set(self.decls) - loaded)
            if missing:
                raise RuntimeError(f"the checkpoint at {path} has no weights for {missing[:8]}")
            self.loaded_from = path
        else:
            initialize_dummy_weights(self.tensors, seed=self.seed)
            self.loaded_from = f"dummy:{self.seed}"
        self.source = path
        self.filled = set(self.decls)
        self.loads += 1
        self.fills += 1

    def bind(self, prefix: str) -> Views:
        return Views(self, prefix)

    def free(self) -> None:
        self.generation += 1
        for buf in self.buffers_.values():
            self.platform.free(buf)
        self.buffers_.clear()
        self.tensors.clear()


class Refit:
    """``refit``: new contents from a checkpoint, same tensors (so no graph records again).
    ``args``: ``{"path": ...}``, default the configured path. Prepare checks the path; execute
    loads it in place and keeps no copy; abort loads the previous contents again from where they
    came from (their checkpoint, or the dummy weights of the same seed). SGLang's
    ``update_weights_from_disk`` (model_runner_components/weight_updater.py) rolls back the same
    way, by loading again, so a refit needs no second copy of the weights in device memory."""

    def __init__(self, store: WeightStore) -> None:
        self.store = store
        self.path = ""
        self.previous: tuple[str, int, str] | None = None

    def prepare(self, args: dict[str, Any]) -> None:
        self.path = str(args.get("path", self.store.path))
        if self.store.asleep:
            raise RuntimeError("the weights are asleep (holder.sleep): wake the engine first")
        checkpoint_shards(self.path)

    def execute(self, args: dict[str, Any]) -> None:
        s = self.store
        self.previous = (s.source, s.loads, s.loaded_from)
        s.fill(self.path)

    def commit(self) -> None:
        self.previous = None

    def abort(self) -> None:
        if self.previous is not None:
            source, loads, loaded_from = self.previous
            self.store.fill(source)
            self.store.loads, self.store.loaded_from = loads, loaded_from
            self.previous = None


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        self.store = WeightStore(ctx.platform, config["weights.path"], config["weights.dummy_seed"],
                                 asleep=config["holder.sleep"])
        self.model = {"model.path": config["model.path"], "model.hf_config": config["model.hf_config"],
                      "model.dtype": config["model.dtype"]}
        """The model config the parameters are declared from (and the state dtypes' ``auto``). Read here
        so that changing it reloads this unit, which ``core.deps`` refuses in place (§5.5.5)."""
        ctx.effect(lambda: self.store.free, label="weights")
        ctx.provide("state.weights@1", self.store)
        ctx.on_action("refit", Refit(self.store))
