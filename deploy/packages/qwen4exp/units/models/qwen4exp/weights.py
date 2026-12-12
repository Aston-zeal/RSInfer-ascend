"""Local indexed Qwen4Exp checkpoint reader for the target model baseline."""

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
