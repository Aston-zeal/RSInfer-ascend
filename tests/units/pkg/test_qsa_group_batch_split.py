"""Contract tests for split-pool (qwen4exp ``kv.paged``) batched QSA decode attention.

CPU bf16 SDPA only: no NPU, no timing, no throughput claim. Numeric gate: G1 for
attention outputs (each element <= one bf16 ULP + absolute floor); G0 applies only
to cache writes, which this attention-only kernel does not perform.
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


qsa = load_module("qsa_batch_split_test", SOURCES / "qsa.py")


def bf16_ulp(reference: torch.Tensor) -> torch.Tensor:
    magnitude = reference.float().abs()
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0**-126)))
    return torch.maximum(torch.pow(torch.tensor(2.0), exponent - 7),
                         torch.tensor(2.0**-133))


def assert_g1(actual: torch.Tensor, expected: torch.Tensor) -> None:
    difference = (actual.float() - expected.float()).abs()
    maximum = bf16_ulp(expected) + G1_FLOOR
    assert bool((difference <= maximum).all()), (
        f"G1 failed: max diff {difference.max().item()}, max allowed {maximum.max().item()}"
    )


class Case:
    def __init__(self, *, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 page_map: torch.Tensor, groups: torch.Tensor, offsets: torch.Tensor,
                 token_counts: torch.Tensor) -> None:
        self.query = query
        self.key = key
        self.value = value
        self.page_map = page_map
        self.groups = groups
        self.offsets = offsets
        self.token_counts = token_counts
        self.max_groups = max(
            int(offsets[i + 1] - offsets[i]) for i in range(query.shape[0])
        )


def make_case(seed: int, requests: list[tuple[int, int, int]], *, per_request_maps: bool = True) -> Case:
    """requests: (full_groups, selected_groups, tail) per request; tail is group ``full``."""
    rng = torch.Generator().manual_seed(seed)
    key = torch.randn(PAGES, PAGE_SIZE, KV_HEADS, DIM, generator=rng, dtype=torch.bfloat16)
    value = torch.randn(PAGES, PAGE_SIZE, KV_HEADS, DIM, generator=rng, dtype=torch.bfloat16)
    shared = torch.randperm(PAGES, generator=rng, dtype=torch.int32)
    rows = []
    for _ in requests:
        rows.append(shared if not per_request_maps else torch.randperm(PAGES, generator=rng, dtype=torch.int32))
    page_map = torch.stack(rows) if per_request_maps else shared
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
    return Case(
        query=torch.randn(len(requests), HEADS, DIM, generator=rng, dtype=torch.bfloat16),
        key=key,
        value=value,
        page_map=page_map,
        groups=torch.cat(groups).to(torch.long),
        offsets=torch.tensor(offsets, dtype=torch.long),
        token_counts=torch.tensor(token_counts, dtype=torch.long),
    )


def split_reference(case: Case) -> torch.Tensor:
    return qsa.attend_groups_batch_split_reference(
        case.query, case.key, case.value, case.page_map, case.groups,
        case.offsets.tolist(), case.token_counts.tolist(),
    )


def split_batch(case: Case, *, pad_value: float = 0.0, flat: bool = False,
                max_groups: int | None = None) -> torch.Tensor:
    key = case.key.reshape(-1, KV_HEADS, DIM) if flat else case.key
    value = case.value.reshape(-1, KV_HEADS, DIM) if flat else case.value
    return qsa.attend_groups_batch_split(
        case.query, key, value, case.page_map, case.groups,
        case.offsets.tolist(), case.token_counts.tolist(),
        max_groups=case.max_groups if max_groups is None else max_groups,
        page_size=PAGE_SIZE, pad_value=pad_value,
    )


def test_split_batch_matches_split_reference_on_ragged_per_request_pages() -> None:
    case = make_case(4601, [(20, 9, 0), (7, 7, 2), (5, 0, 3), (31, 1, 1), (16, 16, 0)])
    assert_g1(split_batch(case), split_reference(case))


def test_split_batch_matches_paired_batch_on_shared_pages() -> None:
    case = make_case(4602, [(12, 12, 0), (9, 4, 2), (6, 0, 1)], per_request_maps=False)
    paired = torch.stack((case.key, case.value), dim=2)
    expected = qsa.attend_groups_batch(
        case.query, paired, case.page_map, case.groups, case.offsets.tolist(),
        case.token_counts.tolist(), max_groups=case.max_groups,
    )
    reference = qsa.attend_groups_batch_reference(
        case.query, paired, case.page_map, case.groups, case.offsets.tolist(),
        case.token_counts.tolist(),
    )
    actual = split_batch(case)
    assert_g1(actual, expected)
    assert_g1(actual, reference)


def test_split_flat_and_4d_caches_are_identical() -> None:
    case = make_case(4603, [(4, 4, 0), (2, 0, 3), (8, 5, 1)])
    assert torch.equal(split_batch(case), split_batch(case, flat=True))


def test_split_single_row_accepts_2d_page_map() -> None:
    case = make_case(4611, [(5, 3, 1)], per_request_maps=True)
    row = case.page_map[0]
    start, end = int(case.offsets[0].item()), int(case.offsets[1].item())
    one_d = qsa.attend_groups_split(
        case.query[0:1], case.key, case.value, row, case.groups[start:end],
        int(case.token_counts[0].item()),
    )
    two_d = qsa.attend_groups_split(
        case.query[0:1], case.key, case.value, case.page_map, case.groups[start:end],
        int(case.token_counts[0].item()),
    )
    assert torch.equal(one_d, two_d)


def test_split_padding_garbage_does_not_change_output() -> None:
    case = make_case(4604, [(9, 9, 2), (3, 0, 2), (14, 5, 3), (6, 6, 0)])
    zero = split_batch(case, pad_value=0.0)
    garbage = split_batch(case, pad_value=1e4)
    assert torch.equal(zero, garbage)
    assert torch.isfinite(garbage).all()


def test_split_hot_path_has_no_host_scalar_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    case = make_case(4612, [(5, 2, 1), (4, 0, 3), (7, 7, 0)])

    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("hot path must not read a device scalar")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    output = split_batch(case)
    assert output.shape == case.query.shape


def test_split_catalog_selection_and_fallback() -> None:
    catalog = KernelCatalog(["npu"])
    qsa.register_group_attention_split(catalog.register)
    shape = {
        "page_size": PAGE_SIZE,
        "dim": DIM,
        "kv_heads": KV_HEADS,
        "heads": HEADS,
        "bf16": 1,
        "batch": 8,
        "max_groups": 100,
    }
    assert catalog.select(qsa.SPLIT_BATCH_DEFINITION, shape).solution == qsa.SPLIT_BATCH_ID
    assert catalog.select(qsa.SPLIT_BATCH_DEFINITION,
                          {**shape, "max_groups": qsa.MAX_BATCH_GROUPS + 1}).solution == qsa.SPLIT_BATCH_REFERENCE
    assert catalog.select(qsa.SPLIT_BATCH_DEFINITION,
                          {**shape, "batch": qsa.MAX_BATCH_REQUESTS + 1}).solution == qsa.SPLIT_BATCH_REFERENCE
    assert catalog.select(qsa.SPLIT_BATCH_DEFINITION,
                          {key: value for key, value in shape.items() if key != "max_groups"}).solution == qsa.SPLIT_BATCH_REFERENCE
    cpu_catalog = KernelCatalog([])
    qsa.register_group_attention_split(cpu_catalog.register)
    assert cpu_catalog.select(qsa.SPLIT_BATCH_DEFINITION, shape).solution == qsa.SPLIT_BATCH_REFERENCE
    assert cpu_catalog.describe(qsa.SPLIT_BATCH_REFERENCE).definition == qsa.SPLIT_BATCH_DEFINITION


def test_split_real_boundary_2048_groups_at_32_requests_selects_native_and_splits() -> None:
    catalog = KernelCatalog(["npu"])
    qsa.register_group_attention_split(catalog.register)
    shape = {
        "page_size": PAGE_SIZE,
        "dim": DIM,
        "kv_heads": KV_HEADS,
        "heads": HEADS,
        "bf16": 1,
        "batch": 32,
        "max_groups": 2048,
    }
    assert catalog.select(qsa.SPLIT_BATCH_DEFINITION, shape).solution == qsa.SPLIT_BATCH_ID
    plan = qsa.plan_batch_chunks(32, 2048, reference_id=qsa.SPLIT_BATCH_REFERENCE)
    assert plan == [16, 16], plan


def test_split_rejects_invalid_layouts_and_over_cap() -> None:
    wrong_map = make_case(4605, [(3, 3, 0), (4, 2, 1)])
    wrong_map.page_map = wrong_map.page_map[:1]
    with pytest.raises(ValueError, match="page_map|invalid split"):
        split_batch(wrong_map)
    wrong_dtype = make_case(4606, [(3, 3, 0), (4, 2, 1)])
    wrong_dtype.key = wrong_dtype.key.float()
    with pytest.raises(ValueError):
        split_batch(wrong_dtype)
    bad_offsets = make_case(4607, [(3, 3, 0), (4, 2, 1)])
    with pytest.raises(ValueError, match="offsets"):
        qsa.validate_batch_inputs(bad_offsets.groups, [0, 3, 4],
                                  bad_offsets.token_counts.tolist(), bad_offsets.max_groups)
    bad_trim = make_case(4608, [(3, 3, 0), (4, 2, 1)])
    with pytest.raises(ValueError, match="token_counts"):
        qsa.validate_batch_inputs(bad_trim.groups, bad_trim.offsets.tolist(), [99, 99],
                                  bad_trim.max_groups)
    too_many = make_case(4609, [(1, 1, 0)] * (qsa.MAX_BATCH_REQUESTS + 1))
    with pytest.raises(ValueError, match=qsa.SPLIT_BATCH_REFERENCE):
        split_batch(too_many)
    too_short = make_case(4613, [(3, 3, 0), (4, 2, 1)])
    with pytest.raises(ValueError):
        qsa.attend_groups_split(
            too_short.query[0:2], too_short.key, too_short.value, too_short.page_map[0],
            too_short.groups, int(too_short.token_counts[0].item()),
        )


def test_split_rejects_two_token_query_and_empty_reference() -> None:
    case = make_case(4614, [(3, 3, 0), (2, 2, 0)])
    with pytest.raises(ValueError, match="split batched"):
        qsa.attend_groups_batch_split(
            torch.randn(2, HEADS * 2, DIM, dtype=torch.bfloat16), case.key, case.value,
            case.page_map, case.groups, case.offsets.tolist(), case.token_counts.tolist(),
            max_groups=case.max_groups,
        )
    with pytest.raises(ValueError, match="at least one request"):
        qsa.attend_groups_batch_split_reference(
            case.query[:0], case.key, case.value, case.page_map, case.groups, [0], [],
        )


def test_cpu_catalog_resolves_split_to_reference_and_matches_existing_reference() -> None:
    case = make_case(4617, [(6, 3, 2), (4, 0, 1), (8, 5, 0)], per_request_maps=False)
    catalog = KernelCatalog([])
    qsa.register_group_attention_split(catalog.register)
    shape = {
        "page_size": PAGE_SIZE, "dim": DIM, "kv_heads": KV_HEADS, "heads": HEADS,
        "bf16": 1, "batch": case.query.shape[0], "max_groups": case.max_groups,
    }
    selected = catalog.select(qsa.SPLIT_BATCH_DEFINITION, shape)
    assert selected.solution == qsa.SPLIT_BATCH_REFERENCE
    assert list(catalog.describe(qsa.SPLIT_BATCH_ID).requires) == ["npu"]
    args = (case.query, case.key, case.value, case.page_map, case.groups,
            case.offsets.tolist(), case.token_counts.tolist())
    kwargs = {"max_groups": case.max_groups, "page_size": PAGE_SIZE}
    resolved = catalog.resolve(qsa.SPLIT_BATCH_REFERENCE)(*args, **kwargs)
    direct = qsa.attend_groups_batch_split_reference(*args, **kwargs)
    assert_g1(resolved, direct)


def test_native_and_reference_accept_the_same_max_groups_signature_and_match_g1() -> None:
    split_case = make_case(4615, [(7, 5, 1), (4, 0, 2), (9, 9, 0)])
    split_catalog = KernelCatalog(["npu"])
    qsa.register_group_attention_split(split_catalog.register)
    split_shape = {
        "page_size": PAGE_SIZE, "dim": DIM, "kv_heads": KV_HEADS, "heads": HEADS,
        "bf16": 1, "batch": split_case.query.shape[0], "max_groups": split_case.max_groups,
    }
    assert split_catalog.select(qsa.SPLIT_BATCH_DEFINITION, split_shape).solution == qsa.SPLIT_BATCH_ID
    split_native = split_catalog.resolve(qsa.SPLIT_BATCH_ID)
    split_reference = split_catalog.resolve(qsa.SPLIT_BATCH_REFERENCE)
    split_args = (split_case.query, split_case.key, split_case.value, split_case.page_map,
                  split_case.groups, split_case.offsets.tolist(), split_case.token_counts.tolist())
    split_kwargs = {"max_groups": split_case.max_groups, "page_size": PAGE_SIZE}
    assert_g1(split_native(*split_args, **split_kwargs),
              split_reference(*split_args, **split_kwargs))

    paired_case = make_case(4616, [(6, 3, 2), (8, 8, 0), (2, 0, 1)], per_request_maps=False)
    paired = torch.stack((paired_case.key, paired_case.value), dim=2)
    paired_catalog = KernelCatalog(["npu"])
    qsa.register_group_attention(paired_catalog.register)
    paired_shape = {
        "page_size": PAGE_SIZE, "dim": DIM, "kv_heads": KV_HEADS, "heads": HEADS,
        "bf16": 1, "batch": paired_case.query.shape[0], "max_groups": paired_case.max_groups,
    }
    assert paired_catalog.select(qsa.BATCH_DEFINITION, paired_shape).solution == qsa.BATCH_ID
    paired_native = paired_catalog.resolve(qsa.BATCH_ID)
    paired_reference = paired_catalog.resolve(qsa.BATCH_REFERENCE)
    paired_args = (paired_case.query, paired, paired_case.page_map, paired_case.groups,
                   paired_case.offsets.tolist(), paired_case.token_counts.tolist())
    paired_kwargs = {"max_groups": paired_case.max_groups}
    assert_g1(paired_native(*paired_args, **paired_kwargs),
              paired_reference(*paired_args, **paired_kwargs))
