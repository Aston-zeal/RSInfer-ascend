"""Contract tests for the batched QSA sparse-attention decode variant.

CPU-only: bf16 tensors and ``torch.nn.functional.scaled_dot_product_attention`` on CPU.
No NPU, no torch_npu, no timing claim. The numeric gate is G1: each attention output
element within one output-dtype ULP of the per-request reference plus an absolute floor.
G0 applies only to cache writes (not this attention-only kernel).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

from core.kernels.unit import KernelCatalog

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "deploy/packages/kernels-w8a8/units/kernels/w8a8"
PAGE_SIZE = 128
KV_HEADS = 2
DIM = 256
HEADS = 24
PAGES = 64
G1_FLOOR = 1e-5


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qsa = load_module("qsa_batch_attention", SOURCES / "qsa.py")


def bf16_ulp(reference: torch.Tensor) -> torch.Tensor:
    """Per-element bf16 ULP: 2**(floor(log2(|x|))-7), with the subnormal floor."""
    magnitude = reference.float().abs()
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0**-126)))
    return torch.maximum(torch.pow(torch.tensor(2.0), exponent - 7),
                         torch.tensor(2.0**-133))


def assert_g1(actual: torch.Tensor, expected: torch.Tensor) -> None:
    difference = (actual.float() - expected.float()).abs()
    maximum = (bf16_ulp(expected) + G1_FLOOR)
    assert bool((difference <= maximum).all()), (
        f"G1 failed: max diff {difference.max().item()}, "
        f"max allowed {maximum.max().item()}"
    )


class Case:
    def __init__(self, *, query: torch.Tensor, cache: torch.Tensor, page_map: torch.Tensor,
                 groups: torch.Tensor, offsets: torch.Tensor, token_counts: torch.Tensor) -> None:
        self.query = query
        self.cache = cache
        self.page_map = page_map
        self.groups = groups
        self.offsets = offsets
        self.token_counts = token_counts
        self.max_groups = max(
            int(offsets[i + 1] - offsets[i]) for i in range(query.shape[0])
        )


def make_case(seed: int, requests: list[tuple[int, int, int]]) -> Case:
    """One (full_groups, selected_groups, tail) tuple per request.

    ``full_groups`` is the prefix's complete four-token groups; selected group ids are a
    subset of ``0 .. full_groups - 1`` and the optional tail is group ``full_groups``.
    """
    rng = torch.Generator().manual_seed(seed)
    cache = torch.randn(PAGES, PAGE_SIZE, 2, KV_HEADS, DIM, generator=rng, dtype=torch.bfloat16)
    page_map = torch.randperm(PAGES, generator=rng, dtype=torch.int32)
    groups: list[torch.Tensor] = []
    offsets = [0]
    token_counts = []
    for full, selected, tail in requests:
        if full >= PAGES * (PAGE_SIZE // 4) or not 0 <= selected <= full or not 0 <= tail < 4:
            raise ValueError("invalid test request")
        chosen = torch.randperm(full, generator=rng)[:selected].sort().values
        if tail:
            chosen = torch.cat((chosen, torch.tensor([full], dtype=torch.long)))
        groups.append(chosen)
        offsets.append(offsets[-1] + len(chosen))
        token_counts.append(4 * selected + tail)
    flat = torch.cat(groups).to(torch.long)
    return Case(
        query=torch.randn(len(requests), HEADS, DIM, generator=rng, dtype=torch.bfloat16),
        cache=cache,
        page_map=page_map,
        groups=flat,
        offsets=torch.tensor(offsets, dtype=torch.long),
        token_counts=torch.tensor(token_counts, dtype=torch.long),
    )


def per_request(case: Case) -> torch.Tensor:
    outputs = []
    for request in range(case.query.shape[0]):
        start = int(case.offsets[request].item())
        end = int(case.offsets[request + 1].item())
        outputs.append(
            qsa.attend_groups(
                case.query[request:request + 1],
                case.cache,
                case.page_map,
                case.groups[start:end],
                int(case.token_counts[request].item()),
                grouped=True,
            )
        )
    return torch.cat(outputs, 0)


def batched(case: Case, *, pad_value: float = 0.0,
            max_groups: int | None = None) -> torch.Tensor:
    return qsa.attend_groups_batch(
        case.query,
        case.cache,
        case.page_map,
        case.groups,
        case.offsets.tolist(),
        case.token_counts.tolist(),
        max_groups=case.max_groups if max_groups is None else max_groups,
        pad_value=pad_value,
    )


def test_batch_matches_per_request_exactly_for_full_equal_length_groups() -> None:
    case = make_case(3501, [(12, 12, 0), (12, 12, 0), (12, 12, 0)])
    expected = per_request(case)
    actual = batched(case)
    assert torch.equal(actual, expected)


def test_batch_ragged_tail_and_budget_zero_g1() -> None:
    # Different selected-group counts, incomplete tails and budget=0 (only the tail group).
    case = make_case(3502, [(20, 9, 0), (7, 7, 2), (5, 0, 3), (31, 1, 1), (16, 16, 0)])
    expected = per_request(case)
    actual = batched(case)
    assert_g1(actual, expected)


def test_padded_positions_are_masked_even_with_garbage() -> None:
    case = make_case(3503, [(9, 9, 2), (3, 0, 2), (14, 5, 3), (6, 6, 0)])
    zero = batched(case, pad_value=0.0)
    garbage = batched(case, pad_value=1e4)
    assert torch.equal(zero, garbage)
    assert torch.isfinite(garbage).all()


def test_batch_slicing_each_request_matches_its_own_batch_call_exactly() -> None:
    case = make_case(3509, [(11, 11, 0), (4, 0, 3), (17, 6, 1), (9, 9, 2)])
    combined = batched(case)
    for request in range(case.query.shape[0]):
        start = int(case.offsets[request].item())
        end = int(case.offsets[request + 1].item())
        single = Case(
            query=case.query[request:request + 1],
            cache=case.cache,
            page_map=case.page_map,
            groups=case.groups[start:end],
            offsets=torch.tensor([0, end - start], dtype=torch.long),
            token_counts=case.token_counts[request:request + 1],
        )
        assert torch.equal(combined[request:request + 1], batched(single))


def test_batch_hot_path_has_no_host_scalar_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    case = make_case(3510, [(5, 2, 1), (4, 0, 3), (7, 7, 0)])

    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("hot path must not read a device scalar")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    output = batched(case)
    assert output.shape == case.query.shape


def test_batch_rejects_a_two_token_query() -> None:
    case = make_case(3511, [(3, 3, 0), (2, 2, 0)])
    case.query = torch.randn(case.query.shape[0], HEADS * 2, DIM, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="batched grouped-attention"):
        batched(case)


def test_batch_selection_and_explicit_fallback() -> None:
    catalog = KernelCatalog(["npu"])
    qsa.register_group_attention(catalog.register)
    shape = {
        "page_size": PAGE_SIZE,
        "dim": DIM,
        "kv_heads": KV_HEADS,
        "heads": HEADS,
        "bf16": 1,
        "batch": 8,
        "max_groups": 100,
    }
    assert catalog.select(qsa.BATCH_DEFINITION, shape).solution == qsa.BATCH_ID
    assert catalog.select(qsa.BATCH_DEFINITION, {**shape, "max_groups": qsa.MAX_BATCH_GROUPS + 1}).solution == qsa.BATCH_REFERENCE
    assert catalog.select(qsa.BATCH_DEFINITION, {**shape, "batch": qsa.MAX_BATCH_REQUESTS + 1}).solution == qsa.BATCH_REFERENCE
    assert catalog.select(qsa.BATCH_DEFINITION, {key: value for key, value in shape.items() if key != "max_groups"}).solution == qsa.BATCH_REFERENCE
    cpu_catalog = KernelCatalog([])
    qsa.register_group_attention(cpu_catalog.register)
    assert cpu_catalog.select(qsa.BATCH_DEFINITION, shape).solution == qsa.BATCH_REFERENCE
    assert cpu_catalog.describe(qsa.BATCH_REFERENCE).definition == qsa.BATCH_DEFINITION


def test_real_boundary_2048_groups_at_32_requests_selects_native_and_splits() -> None:
    catalog = KernelCatalog(["npu"])
    qsa.register_group_attention(catalog.register)
    shape = {
        "page_size": PAGE_SIZE,
        "dim": DIM,
        "kv_heads": KV_HEADS,
        "heads": HEADS,
        "bf16": 1,
        "batch": 32,
        "max_groups": 2048,
    }
    assert catalog.select(qsa.BATCH_DEFINITION, shape).solution == qsa.BATCH_ID
    assert "ties by lower group id" in qsa.SELECTION_CONTRACT
    plan = qsa.plan_batch_chunks(32, 2048)
    assert plan == [16, 16], plan
    assert qsa.plan_batch_chunks(32, 4096) == [11, 11, 10]
    rows = 4 * 2048
    per_request_padded = rows * (2 * KV_HEADS * DIM * 2) + HEADS * rows
    assert max(plan) * per_request_padded <= qsa.MAX_BATCH_PADDED_BYTES


def test_batch_rejects_over_cap_and_invalid_inputs() -> None:
    too_many = make_case(3504, [(1, 1, 0)] * (qsa.MAX_BATCH_REQUESTS + 1))
    with pytest.raises(ValueError, match=qsa.BATCH_REFERENCE):
        batched(too_many)
    too_wide = make_case(3505, [(4, 2, 0), (4, 2, 0)])
    too_wide.groups = torch.arange(2 * (qsa.MAX_BATCH_GROUPS + 1), dtype=torch.long) % (
        PAGES * (PAGE_SIZE // 4)
    )
    too_wide.offsets = torch.tensor([0, qsa.MAX_BATCH_GROUPS + 1,
                                     2 * (qsa.MAX_BATCH_GROUPS + 1)], dtype=torch.long)
    too_wide.token_counts = torch.tensor([4 * qsa.MAX_BATCH_GROUPS + 4,
                                          4 * qsa.MAX_BATCH_GROUPS + 4], dtype=torch.long)
    too_wide.max_groups = qsa.MAX_BATCH_GROUPS + 1
    with pytest.raises(ValueError, match=qsa.BATCH_REFERENCE):
        batched(too_wide)
    wrong_dtype = make_case(3506, [(3, 3, 0), (4, 2, 1)])
    wrong_dtype.query = wrong_dtype.query.float()
    with pytest.raises(ValueError):
        batched(wrong_dtype)
    bad_offsets = make_case(3507, [(3, 3, 0), (4, 2, 1)])
    with pytest.raises(ValueError, match="offsets"):
        qsa.validate_batch_inputs(bad_offsets.groups, [0, 3, 4],
                                  bad_offsets.token_counts.tolist(), bad_offsets.max_groups)
    bad_trim = make_case(3508, [(3, 3, 0), (4, 2, 1)])
    with pytest.raises(ValueError, match="token_counts"):
        qsa.validate_batch_inputs(bad_trim.groups, bad_trim.offsets.tolist(), [99, 99],
                                  bad_trim.max_groups)
    unsorted = make_case(3509, [(5, 3, 1), (4, 2, 0)])
    with pytest.raises(ValueError, match="ascending"):
        qsa.validate_batch_inputs(unsorted.groups.flip(0), unsorted.offsets.tolist(),
                                  unsorted.token_counts.tolist(), unsorted.max_groups)


def test_batch_reference_rejects_empty_requests_and_groups() -> None:
    case = make_case(3512, [(3, 3, 0)])
    with pytest.raises(ValueError, match="at least one request"):
        qsa.attend_groups_batch_reference(
            case.query[:0], case.cache, case.page_map, case.groups, [0], [],
        )
    with pytest.raises(ValueError, match="at least one group"):
        qsa.attend_groups_batch_reference(
            case.query, case.cache, case.page_map, case.groups[:0], [0, 0], [4],
        )


def test_batch_rejects_zero_max_groups() -> None:
    case = make_case(3513, [(2, 2, 0)])
    with pytest.raises(ValueError, match="max_groups"):
        batched(case, max_groups=0)
