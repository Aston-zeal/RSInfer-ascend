"""Model entry and exit operations for a worker holding Qwen4Exp checkpoint tensors."""

from .inputs import PrefillLayout


class Boundaries:
    def __init__(self, output_logits):
        self._output_logits = output_logits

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
            "model.qwen4exp.boundaries@1", Boundaries(ctx.use("hc.output_logits@1"))
        )
