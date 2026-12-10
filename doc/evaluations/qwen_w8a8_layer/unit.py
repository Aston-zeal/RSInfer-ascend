"""Isolate one decoder MLP; use the Qwen package's weight loader and MLP method."""
from core.contracts.model import Assembly
from models.qwen38.unit import Qwen3_5ForCausalLM, params


class Layer(Qwen3_5ForCausalLM):
    def __init__(self, ctx):
        data = ctx.use("replay.inputs@1")
        self.cfg = data.cfg
        self.draft_tokens = 0
        self.hidden = data.hidden
        self.catalog = self
        self.delegate = ctx.use("kernels.catalog@1")
        self.weights = ctx.use("state.weights@1")
        self._assembly = Assembly([], [], [d for d in params(self.cfg, "f32") if ".mlp." in d.name])
        self.weights.declare(self.assembly.weights)
        ctx.register("state.weights@1", self.load_weights)
        self.weights.load()
        self.layer = self.weights.bind("model.layers.0.")

    backends = {}
    stores = {}

    def call(self, name, shape, tokens, scales, ids, probs, active, experts):
        output, self.counts = self.delegate.call(name, shape, tokens, scales, ids, probs, active, experts)
        self.evidence = {"expert_ids": ids.tolist(), "route_probabilities": probs.tolist()}
        return output, self.counts

    def forward(self, input_ids, positions, last_index):
        return self.mlp(self.hidden[input_ids], self.layer.buffers())[last_index]


class Unit:
    def __init__(self, ctx, config):
        ctx.provide("model@1", Layer(ctx))
