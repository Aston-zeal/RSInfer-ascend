"""Reference kernel definitions for the Qwen4Exp model package, and the opt-in batched arm."""

from functools import partial
from importlib.util import find_spec

from core.contracts.kernels import Definition, Implementation, Solution

from . import ops


class Unit:
    def __init__(self, ctx, config):
        del config  # the kernel unit has no configuration; the runtime always passes one
        register = partial(ctx.register, "kernels.catalog@1")
        for name, fn in (
            ("qwen4exp.project@1", ops.project),
            ("qwen4exp.gdn_norm@1", ops.gdn_norm),
            ("qwen4exp.qsa_prolog@1", ops.qsa_prolog),
            ("qwen4exp.qsa_gate@1", ops.qsa_gate),
            ("qwen4exp.qsa_attention@1", ops.qsa_attention),
            ("qwen4exp.float_moe@1", ops.float_moe),
            ("qwen4exp.shared_float@1", ops.shared_float),
            ("qwen4exp.dynamic_quant@1", ops.dynamic_quant),
            ("qwen4exp.route@1", ops.route),
            ("qwen4exp.ple_hash@1", ops.ple_hash),
            ("qwen4exp.ple_lookup@1", ops.ple_lookup),
            ("qwen4exp.ple_project@1", ops.ple_project),
            ("qwen4exp.ple_conv@1", ops.ple_conv),
            ("qwen4exp.ple_conv_verify@1", ops.ple_conv_verify),
            ("qwen4exp.ple_commit@1", ops.ple_commit),
            ("qwen4exp.context_after@1", ops.context_after),
        ):
            solution = "reference." + name.removeprefix("qwen4exp.").removesuffix("@1")
            register(Definition(name, "Qwen4Exp " + name + " reference semantics", solution))
            register(Implementation(Solution(solution, name, ops.__name__ + ":" + fn.__name__), fn))

        if find_spec("triton") is not None:
            register(Implementation(Solution("ascend.qsa_gate_fused", "qwen4exp.qsa_gate@1",
                                             ops.__name__ + ":qsa_gate_fused", requires=["npu"],
                                             shapes={"bf16": [1]}), ops.qsa_gate_fused))

        # Opt-in batched/paged attention arm: same definition contract, its own definition so a
        # default (auto) selection of ``qwen4exp.qsa_attention@1`` keeps the reference solution.
        batched = "qwen4exp.qsa_attention_batched@1"
        fallback = "reference.qsa_attention_batched"
        register(Definition(batched, "Qwen4Exp QSA attention over four-token groups with the same "
                                     "semantics as the reference, without per-token host round trips",
                            fallback))
        register(Implementation(Solution(fallback, batched, ops.__name__ + ":qsa_attention"),
                                ops.qsa_attention))
        register(Implementation(Solution("ascend.qsa_group_attention", batched,
                                         ops.__name__ + ":qsa_attention_batched"),
                                ops.qsa_attention_batched))

        # The cache transaction alone, shared by the batched arm and the decode batch-kernel path.
        cache_update = "qwen4exp.qsa_cache_update@1"
        cache_reference = "reference.qsa_cache_update"
        register(Definition(cache_update, "Qwen4Exp QSA step cache writes and four-token indexer "
                                          "compression, without attention", cache_reference))
        register(Implementation(Solution(cache_reference, cache_update, ops.__name__ + ":qsa_cache_update"),
                                ops.qsa_cache_update))
