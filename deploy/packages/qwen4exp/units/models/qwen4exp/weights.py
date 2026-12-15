"""Qwen4Exp checkpoint readers and strict tensor mapping."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path, PureWindowsPath

import torch
from safetensors import safe_open


class CheckpointWeights:
    """Own one lazy safetensors handle per touched shard and keep the on-disk dtype."""

    def __init__(self, checkpoint, device="cpu"):
        self.root = Path(checkpoint).resolve()
        self.device = torch.device(device)
        self.hf = json.loads((self.root / "config.json").read_bytes())
        if "Qwen4ExpForConditionalGeneration" not in self.hf.get("architectures", ()):
            raise ValueError("expected a Qwen4Exp target checkpoint")
        count = self.hf["text_config"]["num_hidden_layers"]
        if type(count) is not int or count <= 0:
            raise ValueError("invalid decoder layer count")
        self._layers = [[] for _ in range(count)]
        (index,) = self.root.glob("*.safetensors.index.json")
        if not index.resolve().is_relative_to(self.root):
            raise ValueError("index outside checkpoint")
        mapping = json.loads(index.read_bytes()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected a nonempty indexed weight map")
        self._shards = {}
        prefix = "model.language_model.layers."
        for name, shard in mapping.items():
            if not (
                name.startswith(("model.language_model.", "model.visual."))
                or name == "lm_head.weight"
            ):
                continue
            filename = PureWindowsPath(shard)
            if (
                filename.anchor
                or ".." in filename.parts
                or filename.suffix != ".safetensors"
                or "\\" in shard
            ):
                raise ValueError(f"invalid shard path {shard!r}")
            self._shards[name] = shard
            if name.startswith(prefix):
                label, separator, relative = name[len(prefix) :].partition(".")
                if (
                    not separator
                    or not relative
                    or not label.isascii()
                    or not label.isdigit()
                    or str(int(label)) != label
                    or int(label) >= count
                ):
                    raise ValueError(f"invalid decoder tensor {name}")
                self._layers[int(label)].append(relative)
        self._files = {}
        self._stack = ExitStack()
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("checkpoint reader is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        self._files.clear()
        self._stack.close()

    def layer_names(self, layer):
        if not 0 <= layer < len(self._layers):
            raise IndexError(f"invalid layer {layer}")
        return tuple(self._layers[layer])

    def _file(self, name):
        if self._closed:
            raise RuntimeError("checkpoint reader is closed")
        shard = self._shards[name]
        if shard not in self._files:
            path = (self.root / shard).resolve(strict=True)
            if not path.is_relative_to(self.root):
                raise ValueError("shard outside checkpoint")
            self._files[shard] = self._stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        return self._files[shard]

    def read(self, name):
        return self._file(name).get_tensor(name).to(self.device)

    def read_layer(self, layer, name):
        if not 0 <= layer < len(self._layers):
            raise IndexError(f"invalid layer {layer}")
        return self.read(f"model.language_model.layers.{layer}.{name}")

    def read_rows(self, name, start, stop):
        view = self._file(name).get_slice(name)
        shape = view.get_shape()
        if not shape or not 0 <= start <= stop <= shape[0]:
            raise ValueError("row slice outside tensor")
        return view[start:stop].to(self.device)
import math
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .config import Qwen4ExpConfig
from .schema import MAIN, MTP, WeightSpec, ple_shard_specs, weight_specs

_EXPERT = re.compile(
    r"^(?P<prefix>(?:model\.language_model|mtp)\.layers\.\d+\.)mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<projection>gate|up|down)_proj\."
    r"(?P<kind>weight|weight_scale|weight_offset)$"
)
_GDN = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.\d+\.)linear_attn\."
    r"(?P<projection>in_proj_qkv|in_proj_z|in_proj_a|in_proj_b)\.weight$"
)
_LAYER = re.compile(r"^(?P<module>model\.language_model|mtp)\.layers\.(?P<layer>\d+)\.")


def declarations(config: Qwen4ExpConfig, *, expert_start: int = 0, expert_count: int | None = None,
                 include_mtp: bool = True, ple_shard_rows: int | None = None, dtype: str = "bf16",
                 host_ple: bool = True) -> list[Any]:
    """Convert the torch-independent schema to the engine's public weight declarations."""
    from core.contracts.model import WeightDecl

    return [
        WeightDecl(item.name, item.shape, item.format)
        for item in weight_specs(config, expert_start=expert_start, expert_count=expert_count, include_mtp=include_mtp,
                                 ple_shard_rows=ple_shard_rows, dtype=dtype, host_ple=host_ple)
    ]


class PleHostTable:
    """The ngram embedding table in host memory; the device sees only the gathered rows.

    The reference deployment serves this model's engram/PLE embedding with ``cpu_offload``: the
    table stays in host memory, a step gathers the rows its token ids name, and only those rows
    (``tokens * heads * width``) cross to the device. The target's table is 128 shards of
    2500012 rows of 160 BF16 columns, about 95.4 GiB per rank: it does not fit a die, and copying
    it to the device is not attempted anywhere in this package.

    Tensors are kept as the checkpoint iterator hands them over (``safetensors`` keeps the file
    mapping alive, so shards stay valid after the file closes and file-backed pages can be shared
    by the page cache); pass ``copy=True`` to own a private buffer instead.
    """

    def __init__(self, specs: "list[WeightSpec]", *, copy: bool = False) -> None:
        self.specs = {spec.source: spec for spec in specs}
        self.order = [spec.source for spec in specs]
        self.shards: dict[str, Any] = {}
        self.copy = copy
        if specs:
            shapes = {tuple(spec.shape) for spec in specs}
            if len(shapes) != 1:
                raise ValueError("PLE shards must all have the same shape")

    @property
    def rows(self) -> int:
        return next(iter(self.specs.values())).shape[0] if self.specs else 0

    @property
    def width(self) -> int:
        return next(iter(self.specs.values())).shape[1] if self.specs else 0

    def bytes(self) -> int:
        """Host memory the whole table needs, from the declared shapes."""
        return sum(math.prod(spec.shape) * _item_size(spec.format) for spec in self.specs.values())

    def put(self, name: str, value: Any) -> None:
        import torch

        spec = self.specs.get(name)
        if spec is None:
            raise ValueError(f"{name} is not a PLE shard of this table")
        if tuple(int(v) for v in value.shape) != tuple(spec.shape):
            raise ValueError(f"PLE shard {name}: {tuple(value.shape)}, expected {spec.shape}")
        dtype = getattr(torch, _DTYPE[spec.format])
        if value.dtype != dtype:
            value = value.to(dtype)
        self.shards[name] = value.clone() if self.copy else value

    def missing(self) -> list[str]:
        return [name for name in self.order if name not in self.shards]

    def gather(self, ids: Any) -> Any:
        """Rows for ``ids`` (``[tokens, heads]``) as a host tensor ``[tokens, heads * width]``."""
        import torch

        missing = self.missing()
        if missing:
            raise RuntimeError(f"the PLE table has no shard {missing[0]} (loaded after start?)")
        shards = [self.shards[name] for name in self.order]
        rows, width = shards[0].shape
        flat = ids.reshape(-1).to(torch.long)
        which = torch.div(flat, rows, rounding_mode="floor")
        out = torch.empty((flat.numel(), width), dtype=shards[0].dtype)
        for index, shard in enumerate(shards):
            mask = which == index
            if bool(mask.any()):
                out[mask] = shard[(flat[mask] - index * rows).to(torch.long)]
        return out.view(*ids.shape, width).flatten(-2)


_DTYPE = MappingProxyType({"bf16": "bfloat16", "f16": "float16", "f32": "float32", "i8": "int8", "i64": "int64"})
_ITEM_SIZE = MappingProxyType({"bf16": 2, "f16": 2, "f32": 4, "i8": 1, "i64": 8})


def _item_size(fmt: str) -> int:
    return _ITEM_SIZE[fmt]


def random_tensors(raw: Mapping[str, Any], *, seed: int = 1234,
                   ple_shard_rows: int | None = None) -> tuple[Qwen4ExpConfig, dict[str, Any]]:
    """A random checkpoint's tensors by checkpoint name, with the config they describe.

    Every tensor ``weight_specs`` declares appears under its checkpoint name: quantized tensors
    as INT8 with the per-output-channel F32 scale the mapper accepts and the all-zero offset the
    symmetric-quantization gate requires; routed experts one tensor per expert, as the real
    checkpoint has them; the packed GDN projections split back into their four keys.
    ``ple_shard_rows`` shrinks the PLE table so a random checkpoint stays small; the config it
    returns carries the same value, so declarations and files agree.
    """
    import torch

    from .config import Qwen4ExpConfig

    cfg_raw = dict(raw)
    if ple_shard_rows is not None:
        cfg_raw["text_config"] = {**cfg_raw.get("text_config", {}), "ple_shard_rows": ple_shard_rows}
    config = Qwen4ExpConfig.from_hf(cfg_raw)
    text = config.text
    generator = torch.Generator().manual_seed(seed)

    def rand(shape: tuple[int, ...], fmt: str) -> Any:
        dtype = getattr(torch, _DTYPE[fmt])
        if fmt == "i8":
            return torch.randint(-127, 128, shape, generator=generator, dtype=torch.int8)
        if fmt == "i64":
            return torch.zeros(shape, dtype=torch.int64)
        return (0.02 * torch.randn(shape, generator=generator, dtype=torch.float32)).to(dtype)

    specs = weight_specs(config, ple_shard_rows=ple_shard_rows, host_ple=False)
    tensors: dict[str, Any] = {}
    for spec in specs:
        if spec.source:
            value = rand(spec.shape, spec.format)
            if spec.name.endswith("weight_scale"):
                value = rand((spec.shape[0], 1), spec.format)
                tensors[spec.source] = value
                tensors[spec.source.removesuffix("_scale") + "_offset"] = torch.zeros_like(value)
                continue
            tensors[spec.source] = value
            continue
        if spec.name.endswith("in_proj_qkvz.weight") or spec.name.endswith("in_proj_ba.weight"):
            prefix = spec.name.removesuffix("in_proj_qkvz.weight").removesuffix("in_proj_ba.weight")
            value = rand(spec.shape, spec.format)
            if spec.name.endswith("in_proj_qkvz.weight"):
                parts = (text.gdn_qkv_width, text.gdn_value_width)
                names = ("in_proj_qkv", "in_proj_z")
            else:
                parts = (text.linear_value_heads, text.linear_value_heads)
                names = ("in_proj_b", "in_proj_a")
            for name, chunk in zip(names, value.split(parts), strict=True):
                tensors[prefix + name + ".weight"] = chunk.contiguous()
            continue
        base = spec.name.removesuffix("gate_up").removesuffix("down").removesuffix("gate_scales") \
            .removesuffix("up_scales").removesuffix("down_scales")
        experts = spec.shape[0]
        for local in range(experts):
            owner = f"{base}{local}."
            if spec.name.endswith("gate_up"):
                rows, columns = spec.shape[1] // 2, spec.shape[2]
                for name in ("gate", "up"):
                    value = rand((rows, columns), spec.format)
                    tensors[owner + name + "_proj.weight"] = value
                    if spec.format == "i8":
                        scale = rand((rows, 1), "f32")
                        tensors[owner + name + "_proj.weight_scale"] = scale
                        tensors[owner + name + "_proj.weight_offset"] = torch.zeros_like(scale)
            elif spec.name.endswith("down"):
                value = rand(spec.shape[1:], spec.format)
                tensors[owner + "down_proj.weight"] = value
                if spec.format == "i8":
                    scale = rand((spec.shape[1], 1), "f32")
                    tensors[owner + "down_proj.weight_scale"] = scale
                    tensors[owner + "down_proj.weight_offset"] = torch.zeros_like(scale)
            else:
                projection = "gate" if "gate_scales" in spec.name else ("up" if "up_scales" in spec.name else "down")
                tensors[owner + projection + "_proj.weight_scale"] = rand((spec.shape[1], 1), "f32")
    _write_ple_vocabulary(config, tensors, ple_shard_rows is not None
                          or "ple_shard_rows" in (raw.get("text_config") or {}), ple_shard_rows)
    return config, tensors


def write_random_checkpoint(raw: Mapping[str, Any], out: "Any", *, seed: int = 1234,
                            ple_shard_rows: int | None = None, max_shard_bytes: int = 1 << 30) -> dict[str, Any]:
    """Write a random checkpoint in this family's own layout (config + safetensors + index)."""
    from pathlib import Path

    _, tensors = random_tensors(raw, seed=seed, ple_shard_rows=ple_shard_rows)
    cfg_raw = dict(raw)
    if ple_shard_rows is not None:
        cfg_raw["text_config"] = {**cfg_raw.get("text_config", {}), "ple_shard_rows": ple_shard_rows}
    return _save_split(tensors, Path(out), cfg_raw, max_shard_bytes)


def _write_ple_vocabulary(config: Qwen4ExpConfig, tensors: dict[str, Any], shrunk: bool,
                          rows: int | None) -> None:
    """Per-head sizes, offsets and hash multipliers of the generated table.

    The real layout's sizes come from the config; a shrunk random table splits its rows evenly
    across the heads, and the sizes written next to it are the ones its ids must stay inside.
    """
    import torch

    from .config import ple_vocab_sizes

    text = config.text
    if shrunk:
        total = (text.ple_shard_rows if rows is None else rows) * text.ngram_parts
        if total % text.ple_heads:
            raise ValueError("the PLE table of a random checkpoint must divide evenly across its heads")
        sizes = [total // text.ple_heads] * text.ple_heads
    else:
        sizes = ple_vocab_sizes(text.ngram_vocab_base, text.ple_heads)
    offsets, running = [], 0
    for size in sizes:
        offsets.append(running)
        running += size
    multipliers = [2 * index + 1 for index in range(text.ngram)]
    for layer in text.ple_layer_ids:
        base = f"model.language_model.layers.{layer - 1}.ple.ple_embedding."
        tensors[base + "ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.int64)
        tensors[base + "ngram_heads_offsets"] = torch.tensor(offsets, dtype=torch.int64)
        tensors[base + "layer_multipliers"] = torch.tensor(multipliers, dtype=torch.int64)


def _save_split(tensors: Mapping[str, Any], out: "Any", cfg_raw: Mapping[str, Any],
                max_shard_bytes: int) -> dict[str, Any]:
    import json

    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    groups: list[list[str]] = [[]]
    used = 0
    for name in sorted(tensors):
        value = tensors[name]
        size = value.numel() * value.element_size()
        if used and used + size > max_shard_bytes:
            groups.append([])
            used = 0
        groups[-1].append(name)
        used += size
    weight_map: dict[str, str] = {}
    for index, names in enumerate(groups):
        file = f"model-{index + 1:05d}-of-{len(groups):05d}.safetensors"
        save_file({name: tensors[name].contiguous() for name in names}, str(out / file), metadata={"format": "pt"})
        weight_map |= {name: file for name in names}
    total = sum(value.numel() * value.element_size() for value in tensors.values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg_raw, indent=1))
    return {"path": str(out), "tensors": len(tensors), "files": len(groups), "bytes": total}


class CheckpointMapper:
    """Map actual checkpoint names into direct tensors and packed local expert banks."""

    def __init__(self, config: Qwen4ExpConfig, *, expert_start: int = 0, expert_count: int | None = None,
                 include_mtp: bool = True, ple_shard_rows: int | None = None, dtype: str = "bf16",
                 host_ple: PleHostTable | None = None) -> None:
        self.config = config
        self.expert_start = expert_start
        self.include_mtp = include_mtp
        self.host = host_ple
        self.specs = weight_specs(
            config, expert_start=expert_start, expert_count=expert_count, include_mtp=include_mtp,
            ple_shard_rows=ple_shard_rows, dtype=dtype, host_ple=host_ple is not None,
        )
        self.by_name = {item.name: item for item in self.specs}
        self.expert_count = self.by_name[f"model.language_model.layers.0.mlp.experts.down"].shape[0]
        self.direct = {item.source: item for item in self.specs if item.source}
        self.host_specs = {item.source: item for item in ple_shard_specs(
            config, ple_shard_rows=ple_shard_rows, dtype=dtype)} if host_ple is not None else {}
        self.declared = {(MAIN, layer) for layer in range(config.text.layers)}
        if include_mtp:
            self.declared |= {(MTP, layer) for layer in range(config.text.mtp.layers)}

    @property
    def specs_by_name(self) -> dict[str, WeightSpec]:
        return self.by_name

    def _expert(self, name: str) -> tuple[re.Match[str], int] | None:
        match = _EXPERT.fullmatch(name)
        if match is None:
            return None
        prefix = match.group("prefix")
        if prefix + "mlp.gate.weight" not in self.specs_by_name:
            raise ValueError(f"expert tensor belongs to an undeclared layer: {name}")
        expert = int(match.group("expert"))
        if not 0 <= expert < self.config.text.experts:
            raise ValueError(f"expert index outside checkpoint: {name}")
        return match, expert

    def wants_weight(self, name: str) -> bool:
        """False for what this worker must not read: vision, undeclared layers, MTP when off,
        and routed experts outside its contiguous interval. Unknown language keys fail in load()."""
        if name.startswith("model.visual."):
            return False
        if name in self.host_specs:
            return True
        if name.startswith(MTP + ".") and not self.include_mtp:
            return False
        layer = _LAYER.match(name)
        if layer is not None and (layer.group("module"), int(layer.group("layer"))) not in self.declared:
            return False
        expert = self._expert(name)
        return expert is None or self.expert_start <= expert[1] < self.expert_start + self.expert_count

    def _gdn(self, name: str) -> tuple[str, int, int] | None:
        match = _GDN.fullmatch(name)
        if match is None:
            return None
        prefix, projection = match.group("prefix"), match.group("projection")
        text = self.config.text
        if projection in ("in_proj_qkv", "in_proj_z"):
            key = prefix + "linear_attn.in_proj_qkvz.weight"
            offset = 0 if projection == "in_proj_qkv" else text.gdn_qkv_width
            size = text.gdn_qkv_width if projection == "in_proj_qkv" else text.gdn_value_width
        else:
            key = prefix + "linear_attn.in_proj_ba.weight"
            offset = 0 if projection == "in_proj_b" else text.linear_value_heads
            size = text.linear_value_heads
        if key not in self.by_name:
            raise ValueError(f"GDN projection belongs to an undeclared layer: {name}")
        return key, offset, size

    @staticmethod
    def _shape(value: Any) -> tuple[int, ...]:
        return tuple(int(v) for v in value.shape)

    def _copy(self, source: str, value: Any, target: Any, *, scale: bool = False) -> None:
        shape = self._shape(value)
        if scale and len(shape) == 2 and shape[1] == 1:
            value = value.squeeze(-1)
            shape = self._shape(value)
        dtype_ok = value.dtype == target.dtype or (value.is_floating_point() and target.is_floating_point())
        if shape != tuple(target.shape) or not dtype_ok:
            raise ValueError(
                f"invalid checkpoint tensor {source}: {value.dtype} {shape}, "
                f"expected {target.dtype} {tuple(target.shape)}"
            )
        target.copy_(value)

    def load(self, weights: Iterable[tuple[str, Any]], tensors: Mapping[str, Any]) -> set[str]:
        import torch

        loaded: set[str] = set()
        slices: dict[str, set[int]] = {}
        gdn_seen: dict[str, set[str]] = {}
        by_name = self.specs_by_name
        for name, value in weights:
            if name.startswith("model.visual."):
                continue
            if name in self.host_specs:
                if self.host is None:
                    raise ValueError(f"a host PLE table is required for {name}")
                self.host.put(name, value)
                loaded.add(name)
                continue
            if name in self.direct:
                spec = self.direct[name]
                if spec.name in loaded:
                    raise ValueError(f"duplicate checkpoint tensor {name}")
                self._copy(name, value, tensors[spec.name], scale=name.endswith("weight_scale"))
                loaded.add(spec.name)
                continue
            gdn = self._gdn(name)
            if gdn is not None:
                key, offset, size = gdn
                target = tensors[key].narrow(0, offset, size)
                self._copy(name, value, target)
                part = name.rsplit(".", 2)[-2]
                seen = gdn_seen.setdefault(key, set())
                if part in seen:
                    raise ValueError(f"duplicate checkpoint tensor {name}")
                seen.add(part)
                continue
            expert = self._expert(name)
            if expert is not None:
                match, global_expert = expert
                local = global_expert - self.expert_start
                if not 0 <= local < self.expert_count:
                    continue
                prefix = match.group("prefix")
                projection, kind = match.group("projection"), match.group("kind")
                base = prefix + "mlp.experts."
                quantized = (base + "gate_up") in by_name and by_name[base + "gate_up"].format == "i8"
                if kind == "weight_offset":
                    if not quantized:
                        raise ValueError(f"unexpected offset on floating experts: {name}")
                    if value.numel() not in (1, self._shape(value)[0]) or torch.count_nonzero(value).item():
                        raise ValueError(f"expected zero symmetric W8A8 expert offset: {name}")
                    continue
                if kind == "weight_scale" and not quantized:
                    raise ValueError(f"unexpected scale on floating experts: {name}")
                if projection in ("gate", "up") and kind == "weight":
                    key, slot = base + "gate_up", 2 * local + int(projection == "up")
                else:
                    key = base + projection + ("_scales" if kind == "weight_scale" else "")
                    slot = local
                if key not in by_name:
                    raise ValueError(f"unsupported expert tensor: {name}")
                target = tensors[key]
                if projection in ("gate", "up") and kind == "weight":
                    slot_target = target[slot // 2].chunk(2, dim=0)[slot % 2]
                else:
                    slot_target = target[slot]
                self._copy(name, value, slot_target, scale=kind == "weight_scale")
                seen = slices.setdefault(key, set())
                if slot in seen:
                    raise ValueError(f"duplicate checkpoint tensor {name}")
                seen.add(slot)
                continue
            if name.endswith(".weight_offset"):
                source_weight = name.removesuffix("_offset")
                if source_weight not in self.direct or self.direct[source_weight].format != "i8":
                    raise ValueError(f"unexpected quantization offset: {name}")
                if value.numel() not in (1, self._shape(value)[0]) or torch.count_nonzero(value).item():
                    raise ValueError(f"expected zero symmetric W8A8 offset: {name}")
                continue
            raise ValueError(f"unrecognized Qwen4Exp checkpoint tensor: {name}")
        for key, seen in gdn_seen.items():
            expected = {"in_proj_qkv", "in_proj_z"} if key.endswith("in_proj_qkvz.weight") else {"in_proj_a", "in_proj_b"}
            if seen != expected:
                raise ValueError(f"incomplete packed GDN projection {key}: {sorted(seen)}")
            loaded.add(key)
        for key, seen in slices.items():
            target = tensors[key]
            expected = target.shape[0]
            if key.endswith("gate_up"):
                expected *= 2
            if len(seen) != expected:
                raise ValueError(f"incomplete expert bank {key}: {len(seen)} of {expected} slices")
            loaded.add(key)
        return loaded

    def audit_keys(self, names: Iterable[str]) -> dict[str, Any]:
        """Classify a real inventory without allocating tensors; useful for read-only preflight."""
        direct = set(self.direct)
        recognized: set[str] = set()
        unknown: list[str] = []
        vision = 0
        nonlocal_experts = 0
        for name in names:
            if name.startswith("model.visual."):
                vision += 1
                recognized.add(name)
                continue
            if name in direct:
                recognized.add(name)
                continue
            if name in self.host_specs:
                recognized.add(name)
                continue
            if self._gdn(name) is not None:
                recognized.add(name)
                continue
            expert = self._expert(name)
            if expert is not None:
                match, global_expert = expert
                if not self.expert_start <= global_expert < self.expert_start + self.expert_count:
                    nonlocal_experts += 1
                    recognized.add(name)
                    continue
                prefix = match.group("prefix")
                kind = match.group("kind")
                base = prefix + "mlp.experts."
                quantized = base + "gate_up" in self.specs_by_name and self.specs_by_name[base + "gate_up"].format == "i8"
                if kind == "weight" or (quantized and kind in ("weight_scale", "weight_offset")):
                    recognized.add(name)
                else:
                    unknown.append(name)
                continue
            if name.endswith(".weight_offset") and name.removesuffix("_offset") in self.direct:
                if self.direct[name.removesuffix("_offset")].format == "i8":
                    recognized.add(name)
                    continue
            unknown.append(name)
        missing = sorted(direct - recognized)
        return {
            "recognized": len(recognized),
            "missing_direct": missing,
            "unknown": sorted(unknown),
            "vision_tensors_excluded": vision,
            "nonlocal_expert_tensors_excluded": nonlocal_experts,
            "host_ple_shards": len([name for name in recognized if name in self.host_specs]),
            "ok": not missing and not unknown,
        }
