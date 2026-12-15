"""PLE n-gram context must start from EOS for a request without history (t42 PLE-01).

The reference model state fills a fresh request's ngram context with ``eos_token_id`` and only
then appends the request's own tokens (``preflight/reference-src/.../nvidia/model_state.py``).
The PLE slot pool's unused slots are zeros, so the layer must replace a fresh request's context
before hashing; otherwise its first tokens hash against a zero history and every head id differs
from the reference.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "units"))

ple_module = import_module("layers.qwen4exp.ple")
ops = import_module("kernels.qwen4exp.ops")

EOS = 248044
HEADS, HEADS_PER_NGRAM, NGRAM, WIDTH = 16, 8, 3, 160
NG = NGRAM - 1


def _layout():
    sizes, offsets, offset = [], [], 0
    for head in range(HEADS):
        size = 20000000 + 1 + head * 7
        sizes.append(size)
        offsets.append(offset)
        offset += size
    multipliers = [((0x9E3779B97F4A7C15 >> 1) * (i + 1) * 2 + 1) & ((1 << 62) - 1) for i in range(NGRAM)]
    return (torch.tensor(multipliers, dtype=torch.long), torch.tensor(sizes, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


def _hash(context: torch.Tensor, tokens: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    multipliers, sizes, offsets = _layout()
    return ops.ple_hash(tokens, starts, context, multipliers, sizes, offsets, eos=EOS,
                        heads_per_ngram=HEADS_PER_NGRAM, ngram=NGRAM)


def test_context_base_replaces_only_the_requests_without_history():
    context = torch.zeros(3, NG, dtype=torch.long)
    initial = torch.tensor([True, False, False])
    base = ple_module.PleLayer.context_base(context, initial, EOS)
    assert torch.equal(base[0], torch.zeros(NG, dtype=torch.long))
    assert torch.equal(base[1], torch.full((NG,), EOS, dtype=torch.long))
    assert torch.equal(base[2], torch.full((NG,), EOS, dtype=torch.long))
    # 2-D context (per request, one row) keeps working, and a non-bool initial is rejected by shape
    flat = ple_module.PleLayer.context_base(torch.zeros(2, NG, dtype=torch.long),
                                            torch.tensor([False, True]), EOS)
    assert torch.equal(flat, torch.tensor([[EOS, EOS], [0, 0]], dtype=torch.long))


def test_a_fresh_requests_first_tokens_hash_differently_with_a_zero_context():
    """Quantifies the bug: a zero history changes the first tokens' head ids.

    Token 0 has no in-request predecessor, so all 16 heads hash its history from the context
    (both sections: the 2-gram heads use one context slot, the 3-gram heads two). Token 1 uses
    the in-request predecessor for its 2-gram heads and one context slot for its 3-gram heads,
    so only the last ``heads_per_ngram`` ids change. From token ``ngram - 1`` on the window is
    entirely inside the request and the context no longer matters.
    """
    tokens = torch.tensor([11, 12, 13, 14])          # one request, 4 tokens
    starts = torch.tensor([0, 4])
    zero = torch.zeros(1, NG, dtype=torch.long)
    eos = torch.full((1, NG), EOS, dtype=torch.long)
    ids_zero = _hash(zero, tokens, starts)
    ids_eos = _hash(eos, tokens, starts)
    changed = ids_zero != ids_eos
    assert bool(changed[0].all())
    assert bool(changed[1][HEADS - HEADS_PER_NGRAM:].all())
    assert not bool(changed[1][:HEADS - HEADS_PER_NGRAM].any())
    assert not bool(changed[NGRAM - 1:].any())
    assert int(changed.sum()) == HEADS + HEADS_PER_NGRAM


def test_eos_context_ids_match_the_reference_two_token_history():
    """The EOS base is used exactly like a request whose history is EOS, EOS."""
    tokens = torch.tensor([7, 8])                     # fresh request, 2 tokens
    starts = torch.tensor([0, 2])
    base = ple_module.PleLayer.context_base(torch.zeros(1, NG, dtype=torch.long),
                                            torch.tensor([False]), EOS)
    direct = _hash(torch.full((1, NG), EOS, dtype=torch.long), tokens, starts)
    assert torch.equal(_hash(base, tokens, starts), direct)


def test_the_layer_hashes_with_the_eos_context_for_a_fresh_request():
    """The layer must hand `ple_hash` the EOS-filled base, not the pool's zeros."""
    recorded: dict[str, object] = {}

    class Stop(Exception):
        pass

    class RecordingKernels:
        def __call__(self, phase, name):
            def call(*args, **kwargs):
                if name == "qwen4exp.ple_hash@1":
                    recorded["context"] = args[2].clone()
                    recorded["tokens"] = args[0].clone()
                    raise Stop
                raise AssertionError(f"unexpected kernel {name}")
            return call

    class Store:
        def bind(self, layer):
            return SimpleNamespace(buffers=lambda: {
                "context": torch.zeros(4, NG, dtype=torch.long),
                "conv": torch.zeros(4, 8, 4, dtype=torch.bfloat16),
            })

    text = SimpleNamespace(eos=EOS, heads_per_ngram=HEADS_PER_NGRAM, ngram=NGRAM, hc_streams=4,
                           hidden=2560, eps=1e-6)
    layer = ple_module.PleLayer(RecordingKernels(), Store(), text, draft_tokens=0)
    layer.metadata = ple_module.PleMetadata(
        slots=torch.tensor([1]),
        starts=torch.tensor([0, 2]),
        initial=torch.tensor([False]),
        lengths=[2],
        decode=False,
        verify=0,
        track_slots=torch.tensor([0]),
        tokens=torch.tensor([11, 12]),
    )
    multipliers, sizes, offsets = _layout()
    weights = {
        "ple.ple_embedding.layer_multipliers": multipliers,
        "ple.ple_embedding.ngram_heads_vocab_sizes": sizes,
        "ple.ple_embedding.ngram_heads_offsets": offsets,
    }
    with pytest.raises(Stop):
        layer.forward(1, torch.zeros(2, 4 * 2560, dtype=torch.bfloat16), weights)
    context = recorded["context"]
    assert isinstance(context, torch.Tensor)
    assert torch.equal(context, torch.full((1, NG), EOS, dtype=torch.long))


def test_the_layer_rejects_mismatched_initial_state_flags():
    class Store:
        def bind(self, layer):
            return SimpleNamespace(buffers=lambda: {
                "context": torch.zeros(4, NG, dtype=torch.long),
                "conv": torch.zeros(4, 8, 4, dtype=torch.bfloat16),
            })

    text = SimpleNamespace(eos=EOS, heads_per_ngram=HEADS_PER_NGRAM, ngram=NGRAM, hc_streams=4,
                           hidden=2560, eps=1e-6)
    layer = ple_module.PleLayer(lambda phase, name: None, Store(), text, draft_tokens=0)
    layer.metadata = ple_module.PleMetadata(
        slots=torch.tensor([1, 2]), starts=torch.tensor([0, 1, 3]), initial=torch.tensor([False]),
        lengths=[1, 2], decode=False, verify=0, track_slots=torch.tensor([0, 0]),
        tokens=torch.tensor([11, 12, 13]),
    )
    with pytest.raises(RuntimeError, match="initial-state flags"):
        layer.forward(1, torch.zeros(3, 4 * 2560, dtype=torch.bfloat16), {})
