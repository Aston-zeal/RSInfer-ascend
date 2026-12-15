"""Load the BF16 Qwen4Exp image encoder used before the language model's HC input."""

import json
from pathlib import Path
from importlib import import_module

import torch
from safetensors import safe_open


class VisionTower(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    @torch.inference_mode()
    def forward(self, pixels, grid_thw):
        weight = self.encoder.patch_embed.proj.weight
        grid = grid_thw.to(device=weight.device, dtype=torch.long)
        result = self.encoder(
            pixels.to(device=weight.device, dtype=weight.dtype),
            grid_thw=grid,
            return_dict=True,
        )
        return result.pooler_output


def load_vision_tower(checkpoint, device):
    config_cls = import_module(
        "transformers.models.qwen3_vl.configuration_qwen3_vl"
    ).Qwen3VLVisionConfig
    model_cls = import_module(
        "transformers.models.qwen3_vl.modeling_qwen3_vl"
    ).Qwen3VLVisionModel

    root = Path(checkpoint).resolve()
    hf = json.loads((root / "config.json").read_bytes())
    if "Qwen4ExpForConditionalGeneration" not in hf["architectures"]:
        raise ValueError("expected a Qwen4Exp checkpoint")
    vision = hf["vision_config"]
    if vision.get("deepstack_visual_indexes"):
        raise ValueError("this input path supports merged vision features only")
    cfg = config_cls(**vision)
    cfg._attn_implementation = "sdpa"
    encoder = model_cls(cfg).to(dtype=torch.bfloat16)
    (index,) = root.glob("*.safetensors.index.json")
    prefix = "model.visual."
    grouped = {}
    for name, shard in json.loads(index.read_bytes())["weight_map"].items():
        if name.startswith(prefix):
            path = (root / shard).resolve()
            if not path.is_relative_to(root):
                raise ValueError("vision shard outside checkpoint")
            grouped.setdefault(path, []).append(name)
    state = {}
    for path, names in grouped.items():
        with safe_open(path, framework="pt") as f:
            for name in names:
                tensor = f.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"unsupported visual weight dtype for {name}")
                state[name[len(prefix) :]] = tensor
    encoder.load_state_dict(state, strict=True)
    return VisionTower(encoder.to(device)).eval()
