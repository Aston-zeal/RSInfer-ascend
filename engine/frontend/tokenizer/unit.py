# Copyright (c) 2026 sgl-project
"""Adapted from mini-sglang/tokenizer/tokenize.py (9a91cfa, MIT).

See ../LICENSE.mini-sglang. The upstream chat-template -> encode flow is retained;
our wire carries integer columns, so tokenization does not construct torch tensors.

The stop tokens follow SGLang's ``ModelConfig._get_hf_eos_token_id`` (srt/configs/model_config.py;
Apache-2.0, LICENSE.sglang): the ``eos_token_id`` of ``config.json`` and ``generation_config.json``
(each an int or list), unioned with the tokenizer's own EOS token. The config files are read from
``frontend.model_path`` when set, or ``frontend.tokenizer_path`` otherwise.

If the tokenizer has no embedded ``chat_template``, a sibling ``chat_template.jinja`` file is
loaded when present; template keyword arguments are forwarded from
``frontend.chat_template_kwargs``, and ``frontend.add_bos`` prepends the tokenizer's BOS token
when the tokenizer does not add one automatically.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from frontend.interfaces import Message
from core.contracts.multimodal import MAX_VISION_IMAGE_BYTES, VisionImage


def hf_eos_token_ids(path: str) -> set[int]:
    """``_get_hf_eos_token_id``: the ``eos_token_id`` of ``config.json`` and ``generation_config.json``."""
    out: set[int] = set()
    for name in ("config.json", "generation_config.json"):
        file = Path(path, name)
        eos = json.loads(file.read_text()).get("eos_token_id") if file.is_file() else None
        if eos is not None:
            out |= {int(eos)} if isinstance(eos, int) else {int(e) for e in eos}
    return out


def _serialize_pixels(pixels: Any) -> tuple[tuple[int, ...], str, bytes]:
    """Convert one processor image to bounded wire fields without retaining a torch object."""
    import torch

    value = pixels.detach().to(device="cpu").contiguous()
    if value.dtype == torch.float32:
        dtype, data = "f32", value.numpy().tobytes()
    elif value.dtype == torch.bfloat16:
        dtype, data = "bf16", value.view(torch.uint16).numpy().tobytes()
    else:
        raise ValueError("processor returned an unsupported vision pixel dtype")
    return tuple(int(v) for v in value.shape), dtype, data


def prepare_vision(hf: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], processor: Any,
                   resolve_image: Any, **template_options: Any) -> tuple[list[int], list[VisionImage]]:
    """Apply an HF multimodal chat template and bind every image to its exact placeholder span."""
    vision = hf.get("vision_config") or {}
    if vision.get("deepstack_visual_indexes"):
        raise ValueError("deepstack visual injections are unsupported")
    image_token = int(hf["image_token_id"])
    merge = int(vision["spatial_merge_size"])
    if merge < 1:
        raise ValueError("invalid vision spatial merge size")
    chat, images = [], []
    for message in messages:
        content = message["content"]
        if not isinstance(content, str):
            normalized = []
            for part in content:
                if part["type"] == "image_url":
                    source = part["image_url"]
                    if source.get("detail", "auto") != "auto":
                        raise ValueError("explicit image detail is unsupported")
                    images.append(resolve_image(source["url"]))
                    normalized.append({"type": "image"})
                elif part["type"] == "text":
                    normalized.append({"type": "text", "text": part["text"]})
                else:
                    raise ValueError("unknown chat content part")
            content = normalized
        chat.append({"role": message["role"], "content": content})
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **template_options)
    batch = processor(text=[prompt], images=images or None, return_tensors="pt")
    ids = [int(v) for v in batch["input_ids"][0].tolist()]
    placeholders = [index for index, token in enumerate(ids) if token == image_token]
    if not images:
        if placeholders:
            raise ValueError("image placeholders without images")
        return ids, []
    pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
    if pixels.ndim != 2 or pixels.numel() * pixels.element_size() > MAX_VISION_IMAGE_BYTES:
        raise ValueError("vision patch matrix has invalid dimensions or exceeds the request byte limit")
    grids = [[int(v) for v in row] for row in grid.tolist()]
    if len(grids) != len(images) or sum(t * h * w for t, h, w in grids) != pixels.shape[0]:
        raise ValueError("processor image count or patch count mismatch")
    out: list[VisionImage] = []
    patch_offset = placeholder_offset = 0
    for t, h, w in grids:
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError("only spatially divisible single-image grids are supported")
        count = (h // merge) * (w // merge)
        positions = placeholders[placeholder_offset:placeholder_offset + count]
        if len(positions) != count or positions[-1] - positions[0] + 1 != count:
            raise ValueError("processor placeholders differ from image grid")
        patches = t * h * w
        shape, dtype, data = _serialize_pixels(pixels[patch_offset:patch_offset + patches])
        out.append(VisionImage(positions[0], (t, h, w), shape, dtype, data))
        patch_offset += patches
        placeholder_offset += count
    if placeholder_offset != len(placeholders):
        raise ValueError("unbound image placeholders")
    return ids, out


class HFTokenizer:
    def __init__(self, path: str, model_path: str = "", add_bos: bool = False,
                 template_kwargs: Mapping[str, Any] | None = None) -> None:
        if not path:
            raise ValueError("frontend.tokenizer_path must name a local tokenizer directory")
        module = importlib.import_module("transformers")
        self.tokenizer: Any = module.AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("the frontend requires a fast tokenizer for incremental decoding")
        self._backend: Any = self.tokenizer.backend_tokenizer
        template = Path(path, "chat_template.jinja")
        if not getattr(self.tokenizer, "chat_template", None) and template.is_file():
            self.tokenizer.chat_template = template.read_text()
        eos = self.tokenizer.eos_token_id
        self._stop = sorted(hf_eos_token_ids(model_path or path) | ({int(eos)} if eos is not None else set()))
        bos = self.tokenizer.bos_token_id
        if add_bos and bos is None:
            raise ValueError("frontend.add_bos: the tokenizer has no BOS token")
        self.bos = int(bos) if add_bos else None
        """The token a prompt starts with, when the tokenizer does not put it there itself."""
        self.template_kwargs = dict(template_kwargs or {})
        self.vision_path = model_path or path
        self._vision_processor: Any = None

    @property
    def stop_token_ids(self) -> Sequence[int]:
        return self._stop

    def encode(self, text: str) -> list[int]:
        ids = list(self._backend.encode(text, add_special_tokens=True).ids)
        if self.bos is not None and ids[:1] != [self.bos]:
            ids.insert(0, self.bos)
        return ids

    def chat(self, messages: Sequence[Message]) -> list[int]:
        prompt = self.tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False, add_generation_prompt=True, **self.template_kwargs)
        return self.encode(str(prompt))

    def chat_vision(self, messages: Sequence[Mapping[str, Any]], resolve_image: Any) -> tuple[list[int], list[VisionImage]]:
        """Optional multimodal capability; plain ``chat`` remains byte-for-byte unchanged."""
        if self._vision_processor is None:
            module = importlib.import_module("transformers")
            self._vision_processor = module.AutoProcessor.from_pretrained(
                self.vision_path, local_files_only=True, trust_remote_code=True)
        hf = json.loads(Path(self.vision_path, "config.json").read_text(encoding="utf-8"))
        return prepare_vision(hf, messages, self._vision_processor, resolve_image, **self.template_kwargs)

    def decode(self, tokens: Sequence[int]) -> str:
        if not tokens:
            return ""
        ids = tokens if isinstance(tokens, list) else list(tokens)
        return str(self._backend.decode(ids, skip_special_tokens=True))


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("frontend.tokenizer@1", HFTokenizer(config["frontend.tokenizer_path"],
                                                        config["frontend.model_path"], config["frontend.add_bos"],
                                                        dict(config["frontend.chat_template_kwargs"])))
