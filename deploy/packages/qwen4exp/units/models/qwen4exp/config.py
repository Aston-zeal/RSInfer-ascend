"""The Qwen4Exp config boundary, shared by the model and layer units.

The parser lives outside the ``models.qwen4exp`` unit directory so that the layer unit can read
the served config without importing another unit's code (``core.manifest`` forbids cross-unit
imports; units reach each other through services, but a torch-free config parser is data, not a
service). ``models.qwen4exp.config`` re-exports these names for the unit and the recipe.
"""

from ..qwen4exp_spec import (
    MtpConfig,
    Qwen4ExpConfig,
    RopeConfig,
    TextConfig,
    VisionConfig,
    assert_ple_layer_subset,
    hf_config,
    ple_shard_rows,
    ple_vocab_sizes,
)

__all__ = [
    "MtpConfig",
    "Qwen4ExpConfig",
    "RopeConfig",
    "TextConfig",
    "VisionConfig",
    "assert_ple_layer_subset",
    "hf_config",
    "ple_shard_rows",
    "ple_vocab_sizes",
]
