"""Sparse safetensors lookup for Qwen4Exp's causal, per-layer n-gram embeddings."""

from contextlib import ExitStack
from pathlib import Path
import json

import torch
from safetensors import safe_open


class PLETable:
    def __init__(self, checkpoint: Path, layer: int):
        self.root = checkpoint.resolve()
        text = json.loads((self.root / "config.json").read_bytes())["text_config"]
        if not 0 <= layer < text["num_hidden_layers"]:
            raise ValueError("invalid decoder layer")
        self.order = text["ngram_size"]
        self.heads = text["heads_per_ngram"]
        self.eos = text["eos_token_id"]
        self.prefix = f"model.language_model.layers.{layer}.ple.ple_embedding."
        (index,) = self.root.glob("*.safetensors.index.json")
        self.shards = json.loads(index.read_bytes())["weight_map"]
        present = self.prefix + "layer_multipliers" in self.shards
        if (layer + 1 in text["ple_layer_ids"]) != present or not present:
            raise ValueError("layer has no matching configured PLE table")
        self.bank = "ngram_embedding.shard_"
        with ExitStack() as stack:
            files = {}

            def read(name):
                return self._slice(name, stack, files)

            self.mul = read("layer_multipliers")[:].long()
            self.sizes = read("ngram_heads_vocab_sizes")[:].long()
            self.offsets = read("ngram_heads_offsets")[:].long()
            self.shard_rows, self.width = read(self.bank + "0.weight").get_shape()
        if (
            self.order < 2
            or self.heads < 1
            or self.mul.numel() != self.order
            or self.sizes.shape != ((self.order - 1) * self.heads,)
            or self.offsets.shape != self.sizes.shape
            or not self.sizes.gt(0).all()
            or self.offsets.lt(0).any()
        ):
            raise ValueError("invalid PLE n-gram table dimensions")

    def _slice(self, suffix, stack, files):
        name = self.prefix + suffix
        path = (self.root / self.shards[name]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("shard outside checkpoint")
        if path not in files:
            files[path] = stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        return files[path].get_slice(name)

    def lookup(self, tokens, context=()):
        """Return concatenated CPU rows and the request-local causal suffix for the next chunk."""
        if not tokens:
            raise ValueError("expected a nonempty token chunk")
        history = list(context)
        if len(history) >= self.order or self.eos in history:
            raise ValueError("invalid PLE causal suffix")
        windows = []
        for token in tokens:
            windows.append(
                [
                    token,
                    *reversed(history),
                    *([self.eos] * (self.order - 1 - len(history))),
                ]
            )
            history = (
                [] if token == self.eos else (history + [token])[-(self.order - 1) :]
            )
        terms = torch.tensor(windows, dtype=torch.int64) * self.mul.reshape(1, -1)
        mixed = terms[:, 0]
        groups = []
        for order in range(1, self.order):
            mixed = mixed.bitwise_xor(terms[:, order])
            heads = slice((order - 1) * self.heads, order * self.heads)
            groups.append(
                mixed[:, None].remainder(self.sizes[heads]) + self.offsets[heads]
            )
        ids = torch.cat(groups, dim=1)
        rows, inverse = ids.flatten().unique(sorted=True, return_inverse=True)
        values = []
        with ExitStack() as stack:
            files = {}
            last_shard = -1
            table = None
            for row in rows.tolist():
                shard, offset = divmod(row, self.shard_rows)
                if table is None or shard != last_shard:
                    table = self._slice(
                        self.bank + str(shard) + ".weight", stack, files
                    )
                    last_shard = shard
                values.append(table[offset : offset + 1])
        vectors = torch.cat(values).index_select(0, inverse)
        return vectors.reshape(len(windows), -1), tuple(history)
