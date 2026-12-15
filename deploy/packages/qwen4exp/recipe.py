"""RSInfer recipe for Qwen3.8 Flash-Next (``Qwen4ExpForConditionalGeneration``, W8A8+MTP).

A recipe is what ``rsinfer`` knows about one model family: ``matches`` a ``config.json``,
``add_arguments`` for the flags only it has, ``config`` for the config keys only its units read,
``WORKER_ONLY`` for the worker units only it runs, and ``checkpoint``.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

NAME = "qwen4exp"
SERVED_NAME = "Qwen3.8-Flash-Next-W8A8-MTP"
PAGE_SIZE = 128
"""``--page-size`` by default: QSA compresses four-token groups and attends whole groups, so the
page must hold whole groups; 128 is the page the reference deployment serves and the page the
native grouped-attention kernel is shaped for."""
ARCHITECTURES = frozenset({"Qwen4ExpForConditionalGeneration"})
MODEL_TYPES = frozenset({"qwen4_exp"})
WORKER_ONLY = frozenset({"models.qwen4exp", "layers.qwen4exp", "kernels.qwen4exp", "state.qwen4exp_slots"})
"""Worker units of this family alone: a worker serving another family does not load them."""


def matches(cfg: dict[str, Any]) -> bool:
    return bool(ARCHITECTURES & set(cfg.get("architectures") or [])) or cfg.get("model_type") in MODEL_TYPES


def add_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--qwen-expert-parallel",
        action="store_true",
        help="Shard main and MTP routed experts over the assigned ranks in one scheduling domain",
    )


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    """The keys of this family's units. ``cfg`` is the config served (cut to ``--layers``)."""
    from importlib import import_module

    import msgspec

    qwen4exp = import_module("models.qwen4exp.config")
    model_module = import_module("models.qwen4exp.model")
    parsed = qwen4exp.Qwen4ExpConfig.from_hf(cfg)
    result: dict[str, Any] = {
        "model.path": str(model),
        "model.hf_config": cfg,
        "model.dtype": args.dtype,
        "alloc.states": msgspec.json.decode(msgspec.json.encode(
            model_module.states(parsed, args.dtype, PAGE_SIZE))),
        "state.gdn.ssm_dtype": "f32",
        "state.gdn.conv_dtype": "bf16",
        "qwen4exp.expert_parallel": bool(getattr(args, "qwen_expert_parallel", False)),
    }
    if result["qwen4exp.expert_parallel"]:
        ranks = len(args.rank_gpus)
        if ranks < 2 or ranks > parsed.text.experts:
            raise ValueError("expert-parallel rank count must be between 2 and num_experts")
        if args.device != "cpu" and len(set(args.rank_gpus)) != ranks:
            raise ValueError("each expert-parallel rank needs a separate device")
        meet = args.run.resolve() / "comm"
        meet.mkdir(parents=True, exist_ok=True)
        result.update({
            "comm.size": ranks,
            "sched.domains": 1,
            "comm.rendezvous": (meet / uuid.uuid4().hex).as_uri(),
            "comm.device_backend": {"cpu": "gloo", "cuda": "nccl", "npu": "hccl"}[args.device],
        })
    return result


def cut(cfg: dict[str, Any], layers: int) -> dict[str, Any]:
    """The config of a checkpoint cut to the first ``layers`` decoder layers (recipe tests)."""
    if layers < 1:
        return cfg
    text = dict(cfg.get("text_config") or {})
    kinds = list(text.get("layer_types") or ())
    if layers > len(kinds):
        raise ValueError(f"--layers {layers} exceeds the config's {len(kinds)} layers")
    text["num_hidden_layers"] = layers
    text["layer_types"] = kinds[:layers]
    text["ple_layer_ids"] = [index for index in text.get("ple_layer_ids", ()) if index <= layers]
    raw = dict(cfg)
    raw["text_config"] = text
    return raw


PLE_SHARD_ROWS = 4096
"""Rows per ngram-embedding shard of a random test checkpoint. The target's own table is 128
shards of 2500012 rows (about 102 GiB), which no test generates; the shrunk table keeps the
vocabulary coherent by writing matching per-head sizes and offsets next to it."""


def checkpoint(args: argparse.Namespace) -> int:
    """Random weights in this family's checkpoint layout, cut to ``--layers``: for tests that
    exercise the RSInfer path without the target's 250 GB of real weights."""
    from importlib import import_module

    config_module = import_module("models.qwen4exp.config")
    weights = import_module("models.qwen4exp.weights")

    raw = json.loads(args.config.joinpath("config.json").read_text(encoding="utf-8"))
    if not args.layers:
        raise ValueError("Qwen4Exp checkpoints are only generated cut to --layers: the target model is 250 GB")
    raw = cut(raw, args.layers)
    config_module.Qwen4ExpConfig.from_hf(raw)
    rows = int(getattr(args, "qwen_ple_shard_rows", PLE_SHARD_ROWS) or PLE_SHARD_ROWS)
    result = weights.write_random_checkpoint(raw, Path(args.out), seed=args.seed, ple_shard_rows=rows)
    print(f"{args.out}: {result['tensors']} tensors in {result['files']} files, "
          f"{result['bytes'] / 2**20:.1f} MiB, PLE shards of {rows} rows", file=sys.stderr)
    return 0
