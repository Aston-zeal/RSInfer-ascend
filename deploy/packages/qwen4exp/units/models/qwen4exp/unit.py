"""Model entry and exit operations for a worker holding Qwen4Exp checkpoint tensors."""

from .inputs import PrefillLayout


class Boundaries:
    def __init__(self, output_logits, catalog):
        self.catalog = catalog
        self._output_logits = output_logits

    def load_decoder(self, checkpoint, device, rank=0, world_size=1, group=None):
        from .decoder import load_decoder

        return load_decoder(self, checkpoint, device, rank, world_size, group)

    def ple_block(self, checkpoint, layer, text, read_weight):
        from .ple_block import PLEBlock

        return PLEBlock(checkpoint, layer, text, read_weight)

    def linear_decode_block(self, text, read_weight, experts):
        from .baseline_layers import LinearDecodeBlock

        return LinearDecodeBlock(self.catalog, text, read_weight, experts)

    def sparse_decode_block(self, text, read_weight, experts, project=None):
        from .baseline_layers import SparseDecodeBlock

        return SparseDecodeBlock(self.catalog, text, read_weight, experts, project)

    def sparse_attention(self, text, read_weight, project=None):
        from .sparse_attention import SparseAttention

        return SparseAttention(text, read_weight, project)

    def prepare_chat(self, hf, messages, processor, resolve_image, **template_options):
        from .chat_inputs import prepare_chat

        return prepare_chat(hf, messages, processor, resolve_image, **template_options)

    def prompt_positions(self, hf, token_ids, grid, starts):
        from .positions import prompt_positions

        layout = PrefillLayout.from_config(hf)
        spans = zip(starts, grid.tolist() if grid is not None else [], strict=True)
        return prompt_positions(
            token_ids.numel(), spans, layout.merge, token_ids.device
        )

    def load_vision_tower(self, checkpoint, device):
        from .vision import load_vision_tower

        return load_vision_tower(checkpoint, device)

    def prefill(self, hf, token_ids, embedding, images=()):
        layout = PrefillLayout.from_config(hf)
        return layout.residual(token_ids, embedding, images)

    def logits(self, hf, residual, norm, down, up, lm_head):
        layout = PrefillLayout.from_config(hf)
        if lm_head.shape != (hf["text_config"]["vocab_size"], layout.hidden):
            raise ValueError("unexpected LM head shape")
        return self._output_logits(
            residual,
            norm,
            down,
            up,
            lm_head,
            layout.streams,
            hf["text_config"]["rms_norm_eps"],
        )


class Unit:
    def __init__(self, ctx, hf):
        ctx.provide(
            "model.qwen4exp.boundaries@1",
            Boundaries(ctx.use("hc.output_logits@1"), ctx.use("kernels.catalog@1")),
        )
