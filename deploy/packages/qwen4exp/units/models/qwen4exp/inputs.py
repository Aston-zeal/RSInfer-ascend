"""Qwen4Exp prefill entrance for text and pre-encoded images, prior to decoder layer 0."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrefillLayout:
    hidden: int
    streams: int
    image_token: int
    merge: int

    @classmethod
    def from_config(cls, hf):
        if "Qwen4ExpForConditionalGeneration" not in hf.get("architectures", ()):
            raise ValueError("expected a Qwen4Exp conditional-generation checkpoint")
        text, vision = hf["text_config"], hf["vision_config"]
        if vision.get("deepstack_visual_indexes"):
            raise ValueError(
                "deepstack visual injections require a different prefill path"
            )
        layout = cls(
            text["hidden_size"],
            text["hc_count"],
            hf["image_token_id"],
            vision["spatial_merge_size"],
        )
        if (
            min(layout.hidden, layout.streams, layout.merge) < 1
            or vision["out_hidden_size"] != layout.hidden
        ):
            raise ValueError("incompatible vision/text projection or HC layout")
        return layout

    def residual(self, token_ids, embedding, images=()):
        """images are (placeholder start, processor grid THW, projected rows) in prompt order."""
        if token_ids.ndim != 1 or token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected one flattened prompt of integer token ids")
        if embedding.ndim != 2 or embedding.shape[1] != self.hidden:
            raise ValueError("invalid token embedding shape")
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        end = 0
        features = []
        for start, grid, rows in images:
            t, h, w = grid
            count = t * (h // self.merge) * (w // self.merge)
            if (
                min(t, h, w) < 1
                or h % self.merge
                or w % self.merge
                or rows.shape != (count, self.hidden)
            ):
                raise ValueError("vision rows differ from merged grid")
            if start < end or start + count > token_ids.numel():
                raise ValueError("unordered, overlapping or out-of-range image span")
            end = start + count
            mask[start:end] = True
            features.append(rows)
        if not torch.equal(mask, token_ids == self.image_token):
            raise ValueError("image spans disagree with tokenized placeholders")
        if features:
            if any(
                r.device != embedding.device or r.dtype != embedding.dtype
                for r in features
            ):
                raise ValueError(
                    "projected image and text embeddings must share device and dtype"
                )
            hidden = embedding.new_empty((token_ids.numel(), self.hidden))
            hidden[~mask] = torch.nn.functional.embedding(token_ids[~mask], embedding)
            hidden[mask] = torch.cat(features, dim=0)
        else:
            hidden = torch.nn.functional.embedding(token_ids, embedding)
        return hidden.repeat(1, self.streams)
