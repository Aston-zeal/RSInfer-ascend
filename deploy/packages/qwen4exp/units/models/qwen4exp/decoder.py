"""Assemble the target-only Qwen4Exp decoder from authoritative indexed checkpoint tensors."""

from functools import partial

import torch

from .inputs import PrefillLayout
from .weights import CheckpointWeights


def load_decoder(boundaries, checkpoint, device, rank=0, world_size=1, group=None):
    from .decoder_request import Decoder
    from .experts import W8A8Experts

    with CheckpointWeights(checkpoint, device) as store:
        hf = store.hf
        layout = PrefillLayout.from_config(hf)
        text = hf["text_config"]
        types = text["layer_types"]
        if (
            len(types) != text["num_hidden_layers"]
            or not types
            or set(types) - {"linear_attention", "full_attention"}
        ):
            raise ValueError("unexpected decoder layer types or count")
        configured = text.get("ple_layer_ids", [])
        if len(set(configured)) != len(configured) or any(
            type(i) is not int or not 1 <= i <= len(types) for i in configured
        ):
            raise ValueError("invalid one-based PLE layers")
        prefix = "model.language_model."

        def bf(name, shape):
            tensor = store.read(name)
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(f"invalid BF16 tensor or shape for {name}")
            return tensor

        hidden, streams = layout.hidden, layout.streams
        embedding_shape = (text["vocab_size"], hidden)
        embedding = bf(prefix + "embed_tokens.weight", embedding_shape)
        mixer = prefix + "hyper_connection_mixer."
        width = hidden * streams
        low = text["hc_lowrank"]
        output_weights = (
            bf(mixer + "hc_norm.weight", (width,)),
            bf(mixer + "input_mix_weight_down.weight", (low, width)),
            bf(mixer + "input_mix_weight_up.weight", (width, low)),
            bf("lm_head.weight", embedding_shape),
        )
        blocks = []
        ples = {}
        for i, kind in enumerate(types):
            names = store.layer_names(i)
            read = partial(store.read_layer, i)
            has_ple = "ple.key_proj.weight" in names
            if has_ple != (i + 1 in configured):
                raise ValueError(f"PLE configuration differs from weights at layer {i}")
            if has_ple:
                ples[i] = boundaries.ple_block(checkpoint, i, text, read)
            experts = W8A8Experts(
                boundaries.catalog,
                text,
                names,
                read,
                device=device,
                rank=rank,
                world_size=world_size,
                group=group,
            )
            build = (
                boundaries.linear_decode_block
                if kind == "linear_attention"
                else boundaries.sparse_decode_block
            )
            blocks.append((kind, build(text, read, experts)))
        return Decoder(boundaries, hf, embedding, blocks, ples, output_weights)
