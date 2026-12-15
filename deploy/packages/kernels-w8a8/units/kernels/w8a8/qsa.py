"""Symmetric W8A8 QSA projections with a shared activation quantizer."""

from functools import partial
from importlib import import_module

import torch

from core.contracts.kernels import Definition, Implementation, Solution

SPLIT_ID = "ascend.qsa_w8a8_split"
PACKED_ID = "ascend.qsa_w8a8_packed"
"""Opt-in packed q/k/v/index arm, selected only for BF16 hidden width 2560."""


def project(x, separate, packed, widths, *, fused, ops):
    if x.dtype != torch.bfloat16:
        raise ValueError("native QSA W8A8 projections require BF16 activations")
    if fused:
        if packed is None:
            raise ValueError("packed QSA W8A8 projections require a packed INT8 bank")
        pairs = (packed,)
    else:
        pairs = tuple(separate)
    for weight, scale in pairs:
        if weight.dtype != torch.int8:
            raise ValueError("native QSA W8A8 projections require INT8 weights")
        if scale is None or scale.dtype != torch.float32:
            raise ValueError("native QSA W8A8 projections require FP32 scales")
    q, step = ops.npu_dynamic_quant(x)

    def mm(weight, scale):
        return ops.npu_quant_matmul(
            q, weight, scale, pertoken_scale=step, output_dtype=torch.bfloat16
        )

    if fused:
        return mm(*packed).split(widths, dim=-1)
    return tuple(mm(w, s) for w, s in separate)


def register_packed_projections(register, ops=None):
    """Register the opt-in packed q/k/v/index arm (BF16 hidden width 2560 only).

    The four split projections become one quantized GEMM over the concatenated output
    channels. Other widths, including the 6144-wide o_proj, fall back to ``SPLIT_ID``
    through the declared shapes.
    """
    if ops is None:
        ops = import_module("torch_npu")
    name = "qsa.w8a8_projections@1"
    register(
        Implementation(
            Solution(PACKED_ID, name, __name__ + ":project", requires=["npu"],
                     shapes={"hidden": [2560], "bf16": [1]}),
            partial(project, fused=True, ops=ops),
        )
    )


def register_qsa(register, *, packed=True):
    """Register the split native baseline and optionally its packed opt-in arm.

    Direct users retain the historical A/B registration by default. Workers can
    omit the packed candidate so automatic selection stays on the native split
    baseline for every BF16 hidden width.
    """
    name, ref = "qsa.w8a8_projections@1", "reference.qsa_w8a8_split"
    ops = import_module("torch_npu")
    split = partial(project, fused=False, ops=ops)
    # Advertise this on the callable so a catalog reload also updates the input contract.
    setattr(split, "requires_packed_bank", False)
    register(
        Definition(name, "Symmetric BF16-to-W8A8 Q, K, V and indexer projections", ref)
    )
    register(
        Implementation(
            Solution(ref, name, __name__ + ":project", requires=["npu"]),
            split,
        )
    )
    register(
        Implementation(
            Solution(
                SPLIT_ID,
                name,
                __name__ + ":project",
                requires=["npu"],
                shapes={"bf16": [1]},
            ),
            split,
        )
    )
    if packed:
        register_packed_projections(register, ops)


def attend_groups(query, cache, page_map, groups, token_count, *, grouped):
    """Attend to ordered four-token groups; token_count trims the last incomplete group."""
    pages, page_size, pair, kv_heads, dim = cache.shape
    if (
        not pages
        or page_size % 4
        or pair != 2
        or not cache.is_contiguous()
        or query.ndim != 3
        or query.shape[0] != 1
        or query.shape[-1] != dim
        or query.shape[1] % kv_heads
        or page_map.ndim != 1
        or groups.ndim != 1
        or not (4 * (groups.numel() - 1) < token_count <= 4 * groups.numel())
    ):
        raise ValueError("invalid single-row grouped-attention layout")
    if grouped:
        per_page = page_size // 4
        physical = (
            page_map.index_select(0, groups // per_page) * per_page + groups % per_page
        )
        rows = (
            cache.view(-1, 4, 2, kv_heads, dim)
            .index_select(0, physical)
            .flatten(0, 1)[:token_count]
        )
    else:
        slots = (groups[:, None] * 4 + torch.arange(4, device=groups.device)).flatten()[
            :token_count
        ]
        physical = page_map[slots // page_size].long() * page_size + slots % page_size
        rows = cache.flatten(0, 1)[physical]
    key, value = rows.unbind(1)
    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(kv_heads, -1, dim),
        key.transpose(0, 1),
        value.transpose(0, 1),
        scale=dim**-0.5,
    ).reshape_as(query)


BATCH_DEFINITION = "qsa.group_attention_batch@1"
BATCH_REFERENCE = "reference.qsa_group_batch"
BATCH_ID = "ascend.qsa_group_gather_batch"
BATCH_HEADS = 24
MAX_BATCH_REQUESTS = 32
MAX_BATCH_GROUPS = 4096
MAX_BATCH_PADDED_BYTES = 512 * 1024 * 1024
"""Padded K/V + mask cap for one native batch chunk (checked before allocation)."""
MAX_BATCH_PEAK_BYTES = 1024 * 1024 * 1024
"""Peak cap for one chunk: padded + gathered K/V + mask + fp32 SDPA scores."""
SELECTION_CONTRACT = (
    "Caller-side selected groups: score descending, ties by lower group id; selected ids "
    "sorted ascending, incomplete tail group last. The kernel preserves the supplied order "
    "and never re-sorts; call validate_batch_inputs() when the list is not built from a plan. "
    "Native and reference implementations of the same definition must accept the same "
    "keyword signature, including max_groups."
)


def plan_batch_chunks(requests: int, max_groups: int, *, kv_heads: int = 2, dim: int = 256,
                      heads: int = BATCH_HEADS,
                      padded_cap: int = MAX_BATCH_PADDED_BYTES,
                      peak_cap: int = MAX_BATCH_PEAK_BYTES,
                      reference_id: str = BATCH_REFERENCE) -> list[int]:
    """Return balanced request-chunk sizes whose per-chunk buffers fit both caps.

    The caps are checked before any tensor is allocated. A single request that cannot fit
    raises and names ``reference.qsa_group_batch``; the caller must not silently fall back
    to per-request attention.
    """
    if not 1 <= requests <= MAX_BATCH_REQUESTS:
        raise ValueError(
            f"batch must be 1..{MAX_BATCH_REQUESTS}; use {reference_id} outside it"
        )
    if not 1 <= max_groups <= MAX_BATCH_GROUPS:
        raise ValueError(
            f"max_groups must be 1..{MAX_BATCH_GROUPS}; use {reference_id} outside it"
        )
    rows = 4 * max_groups
    kv_bytes_per_row = 2 * kv_heads * dim * 2
    padded_per_request = rows * kv_bytes_per_row + heads * rows
    peak_per_request = 2 * (rows * kv_bytes_per_row) + heads * rows + heads * rows * 4
    if padded_per_request > padded_cap or peak_per_request > peak_cap:
        raise ValueError(
            "a single request exceeds the padded or peak cap; "
            f"use {reference_id} (per-request attention path)"
        )
    fit = min(requests, padded_cap // padded_per_request, peak_cap // peak_per_request)
    if fit < 1:
        raise ValueError(f"no batch chunk fits; use {reference_id}")
    chunks = (requests + fit - 1) // fit
    base, extra = divmod(requests, chunks)
    return [base + 1] * extra + [base] * (chunks - extra)


def _host_ints(values, name: str) -> list[int]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        return [int(value) for value in values.tolist()]
    try:
        return [int(value) for value in values]
    except TypeError as error:
        raise TypeError(f"{name} must be a host sequence or a 1-D tensor") from error


def validate_batch_inputs(groups, offsets, token_counts, max_groups: int, *,
                          requests: int | None = None) -> None:
    """Debug/wiring helper for the host-side contract; not called on the kernel hot path."""
    group_ids = [int(value) for value in groups.tolist()] if isinstance(groups, torch.Tensor) \
        else [int(value) for value in groups]
    starts = _host_ints(offsets, "offsets")
    tokens = _host_ints(token_counts, "token_counts")
    if requests is None:
        requests = len(tokens)
    if len(starts) != requests + 1 or len(tokens) != requests or requests < 1:
        raise ValueError("offsets/token_counts do not match the request count")
    if starts[0] != 0 or starts[-1] != len(group_ids):
        raise ValueError("group offsets must start at 0 and end at groups.numel()")
    counts = [starts[i + 1] - starts[i] for i in range(requests)]
    if any(count <= 0 for count in counts):
        raise ValueError("every request needs at least one selected group")
    if any(not (4 * (count - 1) < token <= 4 * count) for count, token in zip(counts, tokens)):
        raise ValueError("token_counts must trim within each request's selected groups")
    if max_groups != max(counts):
        raise ValueError("max_groups must equal the longest selected-group list")
    for start, end in zip(starts[:-1], starts[1:]):
        selected = group_ids[start:end]
        if any(left >= right for left, right in zip(selected, selected[1:])):
            raise ValueError("selected groups must be strictly ascending, tail group last")


def _batch_validate(query, cache, page_map, groups, offsets, token_counts, max_groups):
    pages, page_size, pair, kv_heads, dim = cache.shape
    starts = _host_ints(offsets, "offsets")
    tokens = _host_ints(token_counts, "token_counts")
    requests = query.shape[0] if query.ndim == 3 else 0
    if requests > MAX_BATCH_REQUESTS:
        raise ValueError(
            f"batch exceeds {MAX_BATCH_REQUESTS}; use {BATCH_REFERENCE} outside it"
        )
    if not 1 <= max_groups <= MAX_BATCH_GROUPS:
        raise ValueError(
            f"max_groups must be 1..{MAX_BATCH_GROUPS}; use {BATCH_REFERENCE} outside it"
        )
    if (
        not pages
        or page_size % 4
        or pair != 2
        or not cache.is_contiguous()
        or query.ndim != 3
        or requests < 1
        or requests > MAX_BATCH_REQUESTS
        or query.shape[1] != BATCH_HEADS
        or query.shape[-1] != dim
        or query.dtype != torch.bfloat16
        or cache.dtype != torch.bfloat16
        or page_map.ndim != 1
        or groups.ndim != 1
        or len(starts) != requests + 1
        or len(tokens) != requests
        or not 1 <= max_groups <= MAX_BATCH_GROUPS
    ):
        raise ValueError("invalid batched grouped-attention layout")
    plan_batch_chunks(requests, max_groups, kv_heads=kv_heads, dim=dim)
    return requests, page_size, pair, kv_heads, dim, starts, tokens


def _attend_batch_chunk(query, cache, page_map, groups, host_offsets, request_start,
                        request_end, host_tokens, max_groups, pad_value):
    requests = request_end - request_start
    rows = 4 * max_groups
    counts = torch.tensor(
        [host_offsets[i + 1] - host_offsets[i] for i in range(request_start, request_end)],
        dtype=torch.long, device=query.device,
    )
    _pages, page_size, pair, kv_heads, dim = cache.shape
    group_start, group_end = host_offsets[request_start], host_offsets[request_end]
    req_of_group = torch.repeat_interleave(torch.arange(requests, device=query.device), counts)
    token_slots = (groups[group_start:group_end, None] * 4
                   + torch.arange(4, device=query.device)).flatten()
    req_of_token = req_of_group.repeat_interleave(4)
    physical = page_map[token_slots // page_size].long() * page_size + token_slots % page_size
    gathered = cache.flatten(0, 1)[physical]
    starts = torch.cumsum(
        torch.cat((torch.zeros(1, dtype=torch.long, device=query.device), 4 * counts)), 0
    )[:-1]
    local = torch.arange(gathered.shape[0], device=query.device) - torch.repeat_interleave(
        starts, 4 * counts
    )
    destination = req_of_token * rows + local
    padded = torch.full(
        (requests * rows, pair, kv_heads, dim), pad_value, dtype=cache.dtype, device=query.device
    )
    padded.index_copy_(0, destination, gathered)
    padded = padded.view(requests, rows, pair, kv_heads, dim)
    key = padded[:, :, 0].permute(0, 2, 1, 3).reshape(requests * kv_heads, rows, dim)
    value = padded[:, :, 1].permute(0, 2, 1, 3).reshape(requests * kv_heads, rows, dim)
    attention_query = query[request_start:request_end].reshape(
        requests, kv_heads, -1, dim
    ).reshape(requests * kv_heads, -1, dim)
    token_tensor = torch.tensor(host_tokens[request_start:request_end], dtype=torch.long,
                                device=query.device)
    valid = torch.arange(rows, device=query.device)[None, :] < token_tensor[:, None]
    mask = valid[:, None, None, :].expand(
        requests, kv_heads, attention_query.shape[1], rows
    ).reshape(requests * kv_heads, attention_query.shape[1], rows)
    attended = torch.nn.functional.scaled_dot_product_attention(
        attention_query, key, value, attn_mask=mask, scale=dim**-0.5
    )
    return attended.reshape(requests, kv_heads, -1, dim).reshape(requests, BATCH_HEADS, dim)


def attend_groups_batch(query, cache, page_map, groups, offsets, token_counts, *,
                        max_groups: int, pad_value: float = 0.0):
    """Masked decode-only SDPA over ragged selected groups in a paired KV pool.

    Pass ``offsets``/``token_counts`` as host sequences and ``max_groups`` as a host int
    (the wiring plan already has them) for zero device scalar reads. ``groups`` is the
    caller's concatenation; see ``SELECTION_CONTRACT`` for its ordering. Oversized
    request sets are split into balanced native chunks before allocation, not per-request
    reference calls.
    """
    requests, _, _, kv_heads, dim, host_offsets, host_tokens = _batch_validate(
        query, cache, page_map, groups, offsets, token_counts, max_groups
    )
    plan = plan_batch_chunks(requests, max_groups, kv_heads=kv_heads, dim=dim)
    outputs = []
    start = 0
    for count in plan:
        outputs.append(_attend_batch_chunk(
            query, cache, page_map, groups, host_offsets, start, start + count,
            host_tokens, max_groups, pad_value,
        ))
        start += count
    return torch.cat(outputs, 0) if len(outputs) > 1 else outputs[0]


def attend_groups_batch_reference(query, cache, page_map, groups, offsets, token_counts, *,
                                  max_groups: int | None = None):
    """Per-request ``attend_groups`` fallback/reference for the batched definition.

    ``max_groups`` is accepted for the same call signature as the native implementation;
    the reference derives its per-request semantics from groups/offsets and ignores it.
    """
    del max_groups
    if query.shape[0] < 1:
        raise ValueError("batched grouped attention needs at least one request")
    if groups.numel() == 0:
        raise ValueError("batched grouped attention needs at least one group")
    starts = _host_ints(offsets, "offsets")
    tokens = _host_ints(token_counts, "token_counts")
    outputs = []
    for request in range(query.shape[0]):
        start, end = starts[request], starts[request + 1]
        outputs.append(
            attend_groups(
                query[request:request + 1],
                cache,
                page_map,
                groups[start:end],
                tokens[request],
                grouped=True,
            )
        )
    return torch.cat(outputs, 0)


def register_group_attention_batch(register):
    """Register the decode-only batched variant plus its per-request reference."""
    register(
        Definition(
            BATCH_DEFINITION,
            "Batched single-token decode attention over ragged per-request selected groups",
            BATCH_REFERENCE,
        )
    )
    register(
        Implementation(
            Solution(BATCH_REFERENCE, BATCH_DEFINITION, __name__ + ":attend_groups_batch_reference"),
            attend_groups_batch_reference,
        )
    )
    register(
        Implementation(
            Solution(
                BATCH_ID,
                BATCH_DEFINITION,
                __name__ + ":attend_groups_batch",
                requires=["npu"],
                shapes={
                    "page_size": [128],
                    "dim": [256],
                    "kv_heads": [2],
                    "heads": [24],
                    "bf16": [1],
                    "batch": list(range(1, MAX_BATCH_REQUESTS + 1)),
                    "max_groups": list(range(1, MAX_BATCH_GROUPS + 1)),
                },
            ),
            attend_groups_batch,
        )
    )


SPLIT_BATCH_DEFINITION = "qsa.group_attention_batch_split@1"
SPLIT_BATCH_REFERENCE = "reference.qsa_group_batch_split"
SPLIT_BATCH_ID = "ascend.qsa_group_gather_batch_split"


def _split_cache(cache: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    if cache.ndim == 4:
        pages, page, kv_heads, dim = cache.shape
        return cache.reshape(pages * page, kv_heads, dim), pages
    if cache.ndim == 3:
        slots, kv_heads, dim = cache.shape
        if page_size <= 0 or slots % page_size:
            raise ValueError("split KV slots must contain whole pages")
        return cache, slots // page_size
    raise ValueError("split KV cache must be (pages, page_size, kv_heads, dim) or flat slots")


def _split_physical(page_map: torch.Tensor, request: torch.Tensor | None,
                    logical_page: torch.Tensor, offset: torch.Tensor, page_size: int) -> torch.Tensor:
    if page_map.ndim == 2:
        if request is None:
            raise ValueError("a per-request page_map needs request indices")
        page = page_map[request, logical_page]
    else:
        page = page_map[logical_page]
    return page.long() * page_size + offset


def _split_validate(query, key_cache, value_cache, page_map, page_size):
    key_flat, pages = _split_cache(key_cache, page_size)
    value_flat, value_pages = _split_cache(value_cache, page_size)
    _, page, kv_heads, dim = key_cache.shape if key_cache.ndim == 4 else (
        0, page_size, key_flat.shape[1], key_flat.shape[2]
    )
    if (
        pages != value_pages
        or key_flat.shape != value_flat.shape
        or key_flat.dtype != value_flat.dtype
        or key_flat.dtype != torch.bfloat16
        or query.ndim != 3
        or query.shape[0] < 1
        or query.shape[-1] != dim
        or query.shape[1] % kv_heads
        or page_map.ndim not in (1, 2)
        or (page_map.ndim == 1 and page_map.numel() != pages)
        or (page_map.ndim == 2 and tuple(page_map.shape) != (query.shape[0], pages))
    ):
        raise ValueError("invalid split-pool grouped-attention layout")
    return key_flat, value_flat, page, kv_heads, dim


def attend_groups_split(query, key_cache, value_cache, page_map, groups, token_count, *,
                        page_size: int = 128):
    """Single-row sparse attention over a split key/value cache (qwen4exp kv.paged)."""
    map_row = page_map if page_map.ndim == 1 else page_map[0]
    key_flat, value_flat, page_size, kv_heads, dim = _split_validate(
        query, key_cache, value_cache, map_row, page_size,
    )
    if (
        query.shape[0] != 1
        or query.shape[1] != BATCH_HEADS
        or not (4 * (groups.numel() - 1) < token_count <= 4 * groups.numel())
        or groups.ndim != 1
    ):
        raise ValueError("invalid single-row split grouped-attention layout")
    slots = (groups[:, None] * 4 + torch.arange(4, device=query.device)).flatten()[:token_count]
    logical_page = slots // page_size
    physical = _split_physical(map_row, None, logical_page, slots % page_size, page_size)
    key = key_flat[physical]
    value = value_flat[physical]
    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(kv_heads, -1, dim),
        key.transpose(0, 1),
        value.transpose(0, 1),
        scale=dim**-0.5,
    ).reshape_as(query)


def _split_batch_validate(query, key_cache, value_cache, page_map, groups, offsets,
                          token_counts, max_groups, page_size):
    key_flat, value_flat, page_size, kv_heads, dim = _split_validate(
        query, key_cache, value_cache, page_map, page_size
    )
    starts = _host_ints(offsets, "offsets")
    tokens = _host_ints(token_counts, "token_counts")
    requests = query.shape[0] if query.ndim == 3 else 0
    if requests > MAX_BATCH_REQUESTS:
        raise ValueError(
            f"split batch exceeds {MAX_BATCH_REQUESTS}; use {SPLIT_BATCH_REFERENCE} outside it"
        )
    if not 1 <= max_groups <= MAX_BATCH_GROUPS:
        raise ValueError(
            f"split max_groups must be 1..{MAX_BATCH_GROUPS}; "
            f"use {SPLIT_BATCH_REFERENCE} outside it"
        )
    if (
        requests < 1
        or requests > MAX_BATCH_REQUESTS
        or query.shape[1] != BATCH_HEADS
        or groups.ndim != 1
        or page_map.ndim not in (1, 2)
        or (page_map.ndim == 2 and page_map.shape[0] != requests)
        or len(starts) != requests + 1
        or len(tokens) != requests
        or not 1 <= max_groups <= MAX_BATCH_GROUPS
    ):
        raise ValueError("invalid split batched grouped-attention layout")
    plan_batch_chunks(requests, max_groups, kv_heads=kv_heads, dim=dim,
                      reference_id=SPLIT_BATCH_REFERENCE)
    return key_flat, value_flat, page_size, kv_heads, dim, starts, tokens


def _split_batch_chunk(query, key_flat, value_flat, page_map, page_size, groups,
                       host_offsets, request_start, request_end, host_tokens, max_groups,
                       pad_value):
    requests = request_end - request_start
    rows = 4 * max_groups
    kv_heads, dim = key_flat.shape[1], key_flat.shape[2]
    counts = torch.tensor(
        [host_offsets[i + 1] - host_offsets[i] for i in range(request_start, request_end)],
        dtype=torch.long, device=query.device,
    )
    group_start, group_end = host_offsets[request_start], host_offsets[request_end]
    # Offsets are already on the host. Avoid synchronizing to infer both output sizes.
    group_count = group_end - group_start
    req_of_group = torch.repeat_interleave(
        torch.arange(requests, device=query.device), counts, output_size=group_count
    )
    token_slots = (groups[group_start:group_end, None] * 4
                   + torch.arange(4, device=query.device)).flatten()
    req_of_token = req_of_group.repeat_interleave(4)
    logical_page = token_slots // page_size
    map_chunk = page_map if page_map.ndim == 1 else page_map[request_start:request_end]
    physical = _split_physical(map_chunk, req_of_token, logical_page, token_slots % page_size,
                               page_size)
    gathered_key = key_flat[physical]
    gathered_value = value_flat[physical]
    starts = torch.cumsum(
        torch.cat((torch.zeros(1, dtype=torch.long, device=query.device), 4 * counts)), 0
    )[:-1]
    local = torch.arange(gathered_key.shape[0], device=query.device) - torch.repeat_interleave(
        starts, 4 * counts, output_size=4 * group_count
    )
    destination = req_of_token * rows + local
    padded_key = torch.full(
        (requests * rows, kv_heads, dim), pad_value, dtype=key_flat.dtype, device=query.device
    )
    padded_value = torch.full(
        (requests * rows, kv_heads, dim), pad_value, dtype=value_flat.dtype, device=query.device
    )
    padded_key.index_copy_(0, destination, gathered_key)
    padded_value.index_copy_(0, destination, gathered_value)
    key = padded_key.view(requests, rows, kv_heads, dim).permute(0, 2, 1, 3).reshape(
        requests * kv_heads, rows, dim
    )
    value = padded_value.view(requests, rows, kv_heads, dim).permute(0, 2, 1, 3).reshape(
        requests * kv_heads, rows, dim
    )
    attention_query = query[request_start:request_end].reshape(
        requests, kv_heads, -1, dim
    ).reshape(requests * kv_heads, -1, dim)
    token_tensor = torch.tensor(host_tokens[request_start:request_end], dtype=torch.long,
                                device=query.device)
    valid = torch.arange(rows, device=query.device)[None, :] < token_tensor[:, None]
    mask = valid[:, None, None, :].expand(
        requests, kv_heads, attention_query.shape[1], rows
    ).reshape(requests * kv_heads, attention_query.shape[1], rows)
    attended = torch.nn.functional.scaled_dot_product_attention(
        attention_query, key, value, attn_mask=mask, scale=dim**-0.5
    )
    return attended.reshape(requests, kv_heads, -1, dim).reshape(requests, BATCH_HEADS, dim)


def attend_groups_batch_split(query, key_cache, value_cache, page_map, groups, offsets,
                              token_counts, *, max_groups: int, page_size: int = 128,
                              pad_value: float = 0.0):
    """Masked decode-only SDPA over ragged selected groups in split key/value caches.

    ``page_map`` is either a logical-page -> physical-page vector shared by the batch or a
    ``[requests, pages]`` matrix (qwen4exp's ``req_to_token`` pages differ per request).
    ``key_cache``/``value_cache`` accept either ``[pages, page_size, kv_heads, dim]`` or the
    flattened ``[pages * page_size, kv_heads, dim]`` pools that ``kv.paged`` exposes.
    Pass host ``offsets``/``token_counts``/``max_groups`` for zero device scalar reads.
    Selected groups remain caller-side; see ``SELECTION_CONTRACT``.
    """
    key_flat, value_flat, page_size, kv_heads, dim, host_offsets, host_tokens = (
        _split_batch_validate(query, key_cache, value_cache, page_map, groups, offsets,
                              token_counts, max_groups, page_size)
    )
    plan = plan_batch_chunks(query.shape[0], max_groups, kv_heads=kv_heads, dim=dim,
                             reference_id=SPLIT_BATCH_REFERENCE)
    outputs = []
    start = 0
    for count in plan:
        outputs.append(_split_batch_chunk(
            query, key_flat, value_flat, page_map, page_size, groups, host_offsets,
            start, start + count, host_tokens, max_groups, pad_value,
        ))
        start += count
    return torch.cat(outputs, 0) if len(outputs) > 1 else outputs[0]


def attend_groups_batch_split_reference(query, key_cache, value_cache, page_map, groups,
                                        offsets, token_counts, *, max_groups: int | None = None,
                                        page_size: int = 128):
    """Per-request split-cache ``attend_groups_split`` fallback/reference.

    ``max_groups`` is accepted for the same call signature as the native implementation;
    the per-request reference derives its semantics from groups/offsets and ignores it.
    """
    del max_groups
    if query.shape[0] < 1:
        raise ValueError("batched split attention needs at least one request")
    if groups.numel() == 0:
        raise ValueError("batched split attention needs at least one group")
    starts = _host_ints(offsets, "offsets")
    tokens = _host_ints(token_counts, "token_counts")
    outputs = []
    for request in range(query.shape[0]):
        start, end = starts[request], starts[request + 1]
        request_map = page_map if page_map.ndim == 1 else page_map[request]
        outputs.append(
            attend_groups_split(
                query[request:request + 1],
                key_cache,
                value_cache,
                request_map,
                groups[start:end],
                tokens[request],
                page_size=page_size,
            )
        )
    return torch.cat(outputs, 0)


def register_group_attention_split(register):
    """Register the split-cache batched variant plus its per-request reference."""
    register(
        Definition(
            SPLIT_BATCH_DEFINITION,
            "Batched single-token decode attention over split paged key/value caches",
            SPLIT_BATCH_REFERENCE,
        )
    )
    register(
        Implementation(
            Solution(SPLIT_BATCH_REFERENCE, SPLIT_BATCH_DEFINITION,
                     __name__ + ":attend_groups_batch_split_reference"),
            attend_groups_batch_split_reference,
        )
    )
    register(
        Implementation(
            Solution(
                SPLIT_BATCH_ID,
                SPLIT_BATCH_DEFINITION,
                __name__ + ":attend_groups_batch_split",
                requires=["npu"],
                shapes={
                    "page_size": [128],
                    "dim": [256],
                    "kv_heads": [2],
                    "heads": [24],
                    "bf16": [1],
                    "batch": list(range(1, MAX_BATCH_REQUESTS + 1)),
                    "max_groups": list(range(1, MAX_BATCH_GROUPS + 1)),
                },
            ),
            attend_groups_batch_split,
        )
    )


def register_group_attention(register):
    name, ref = "qsa.group_attention@1", "reference.qsa_token_gather"
    register(
        Definition(
            name,
            "Single-row sparse attention over four-token groups in a paired KV page pool",
            ref,
        )
    )
    register(
        Implementation(
            Solution(ref, name, __name__ + ":attend_groups"),
            partial(attend_groups, grouped=False),
        )
    )
    register(
        Implementation(
            Solution(
                "ascend.qsa_group_gather",
                name,
                __name__ + ":attend_groups",
                requires=["npu"],
                shapes={
                    "page_size": [128],
                    "dim": [256],
                    "kv_heads": [2],
                    "heads": [24],
                    "bf16": [1],
                },
            ),
            partial(attend_groups, grouped=True),
        )
    )
    register_group_attention_batch(register)


class PairedKVSequence:
    """One sequence's logical pages in a worker-owned paired KV pool."""

    def __init__(self, pool, page_map, attention):
        if (
            pool.ndim != 5
            or pool.shape[2] != 2
            or pool.shape[1] % 4
            or not pool.is_contiguous()
        ):
            raise ValueError("expected contiguous four-token-aligned paired KV pages")
        if (
            page_map.ndim != 1
            or page_map.device != pool.device
            or page_map.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected device-resident logical-to-physical page map")
        self.pool = pool
        self.page_map = page_map
        self.attention = attention
        self.length = 0

    def append(self, key, value):
        """Write a contiguous prefix extension, including chunks spanning pages."""
        size = self.pool.shape[1]
        stop = self.length + key.shape[0]
        if (
            key.ndim != 3
            or key.shape != value.shape
            or key.shape[1:] != self.pool.shape[3:]
            or not key.shape[0]
        ):
            raise ValueError("incompatible KV rows")
        if stop > self.page_map.numel() * size:
            raise ValueError("sequence exceeds assigned pages")
        logical = torch.arange(self.length, stop, device=self.pool.device)
        physical = self.page_map[logical // size].long() * size + logical % size
        self.pool.flatten(0, 1).index_copy_(
            0, physical, torch.stack((key, value), dim=1)
        )
        self.length = stop

    def attend(self, query, complete_groups):
        """Selected unique complete group IDs come from the causal indexer for this prefix."""
        full, tail = divmod(self.length, 4)
        if (
            not self.length
            or complete_groups.ndim != 1
            or complete_groups.numel() > full
        ):
            raise ValueError("incompatible sparse group count for current prefix")
        groups = complete_groups.sort().values
        if tail:
            groups = torch.cat((groups, groups.new_tensor([full])))
        return self.attention(
            query, self.pool, self.page_map, groups, 4 * complete_groups.numel() + tail
        )
