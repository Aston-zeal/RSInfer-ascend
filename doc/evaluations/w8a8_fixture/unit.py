"""One expert layer as a model for worker-level numerical acceptance."""

from core.contracts.model import Assembly


class Unit:
    def __init__(self, ctx, config):
        self.data = ctx.use("replay.inputs@1")
        self.catalog = ctx.use("kernels.catalog@1")
        store = ctx.use("state.weights@1")
        self.assembly = Assembly([], [], self.data.declarations)
        self.backends, self.stores = {}, {}
        store.declare(self.assembly.weights)
        ctx.register("state.weights@1", self.load_weights)
        store.load()
        self.weights = store.bind("expert.")
        ctx.provide("model@1", self)

    @staticmethod
    def load_weights(source, tensors):
        loaded = set()
        for name, value in source:
            tensors[name].copy_(value)
            loaded.add(name)
        return loaded

    def forward(self, input_ids, positions, last_index):
        data = self.data
        output, counts = self.catalog.call(
            "moe.w8a8_experts@1", {"tokens": len(input_ids), "width": data.tokens.shape[1]},
            data.tokens[input_ids], data.scales[input_ids], data.ids[input_ids], data.probs[input_ids],
            data.active[input_ids], self.weights.buffers(),
        )
        self.counts = counts
        return output[last_index]
