"""Qwen4Exp PLE slot-state unit."""

from ..qwen4exp_ple import PleSlots


class Unit:
    def __init__(self, ctx, config):
        del config  # the store reads its declarations from the model, not from config
        store = PleSlots(ctx.platform, ctx.use("state.holder@1"))
        # ``ctx.effect`` runs the setup now and keeps what it returns as the unload hook, so the
        # store's teardown has to be handed over, not called here (upstream stores do the same).
        ctx.effect(lambda: store.free, label="Qwen4Exp PLE slots")
        ctx.provide("state.qwen4exp.ple@1", store)
