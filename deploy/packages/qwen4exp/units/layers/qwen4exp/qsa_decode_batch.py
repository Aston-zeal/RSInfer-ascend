"""Decode-side wiring from Qwen4Exp's PLE-free QSA state to the split-pool batch kernel.

The kernel (``qsa.group_attention_batch_split@1`` / ``ascend.qsa_group_gather_batch_split``)
takes host-built selection metadata and asks for no device scalar read:

* ``groups``: every request's selected complete groups ascending, then its incomplete tail group
  (``SELECTION_CONTRACT``: score descending, ties by lower id, selected ascending, tail last);
* ``offsets`` / ``token_counts`` / ``max_groups``: host integers, so neither the kernel nor this
  builder calls ``.tolist()`` or a device scalar read;
* ``page_map``: ``[requests, pages]`` logical-page -> physical-page ids over the flat pools,
  which ``kv.paged`` exposes per request.

Everything except the small amount of host bookkeeping is a device operation, so a decode step
costs one kernel call per QSA layer per <=32-request chunk instead of one SDPA per request.
"""

from __future__ import annotations

from typing import Any

import torch

MAX_BATCH_REQUESTS = 32
"""The kernel's per-call request cap; larger steps are chunked here, never per request."""


def _request_counts(complete: int, tail: int, budget: int) -> tuple[int, int]:
    """(groups, tokens) one decode request attends to: selected complete groups + tail."""
    selected = min(budget, complete)
    return selected + (1 if tail else 0), 4 * selected + tail


def build(case: dict[str, Any], *, page_size: int, budget: int, compress: int = 4,
          step_cache: dict[Any, Any] | None = None) -> dict[str, Any]:
    """Host metadata plus the device ``groups``/``page_map`` for one decode step.

    ``case`` carries the step's device tensors (``q``, ``compressed``, ``req_to_token``,
    ``token_rows``, ``index_q``) and the host layout entries (row/begin/tokens/start).
    """
    device = case["q"].device
    layout = case["layout"]
    req_to_token = case["req_to_token"]
    compressed = case["compressed"]
    pages = int(case["key_flat"].shape[0]) // page_size
    cache_key = (page_size, pages, budget, compress)
    if step_cache is not None and cache_key in step_cache:
        shared = step_cache[cache_key]
        if "groups" in shared:
            return shared
        return _select_sparse(case, shared, budget)
    if any(int(request["tokens"]) != 1 for request in layout):
        raise ValueError("the split batch kernel is decode-only (one token per request)")
    rows = [int(request["row"]) for request in layout]
    starts = [int(request["start"]) for request in layout]
    complete = [(start + 1) // compress for start in starts]
    tails = [(start + 1) - compress * count for start, count in zip(starts, complete, strict=True)]
    counts = [_request_counts(count, tail, budget) for count, tail in zip(complete, tails, strict=True)]
    group_counts = [count for count, _ in counts]
    token_counts = [tokens for _, tokens in counts]
    max_groups = max(group_counts)
    max_complete = max(complete) if complete else 0
    starts_offsets = [0]
    for count in group_counts:
        starts_offsets.append(starts_offsets[-1] + count)

    request_rows = (torch.tensor(rows, dtype=torch.long, device=device)
                    if step_cache is None else case["token_rows"])
    width = int(req_to_token.shape[1]) // page_size
    taken = min(pages, width)
    page_map = torch.zeros((len(layout), pages), dtype=torch.long, device=device)
    if taken:
        columns = torch.arange(taken, device=device) * page_size
        page_map[:, :taken] = torch.div(
            req_to_token[request_rows.unsqueeze(-1), columns.unsqueeze(0)], page_size,
            rounding_mode="floor")
    meta = {
        "offsets": starts_offsets,
        "token_counts": token_counts,
        "max_groups": max_groups,
        "page_map": page_map,
        "group_counts": group_counts,
        "chunks": chunk_sizes(len(layout)),
    }
    if step_cache is not None:
        # Flatten ragged rows by known offsets, avoiding a dynamic boolean gather.
        sizes = torch.tensor(group_counts, dtype=torch.long, device=device)
        req = torch.repeat_interleave(torch.arange(len(rows), device=device), sizes,
                                      output_size=starts_offsets[-1])
        col = torch.arange(starts_offsets[-1], device=device) - (sizes.cumsum(0) - sizes)[req]
        if max_complete <= budget:
            # Every group survives. The ascending ids include each partial tail.
            meta["groups"] = col
            step_cache[cache_key] = meta
            return meta
        groups = torch.arange(max_complete, device=device)
        complete_per_row = torch.tensor(complete, dtype=torch.long, device=device).unsqueeze(1)
        invalid = groups.unsqueeze(0) >= complete_per_row
        slots = req_to_token[request_rows.unsqueeze(1), groups.unsqueeze(0) * compress]
        shared = dict(meta=meta, complete=complete_per_row, invalid=invalid, req=req, col=col,
                      slots=torch.div(slots.masked_fill(invalid, 0), compress, rounding_mode="floor"))
        step_cache[cache_key] = shared
        return _select_sparse(case, shared, budget)
    complete_tensor = torch.tensor(complete, dtype=torch.long, device=device)
    # Score every available complete group of every request, exactly as the reference selects:
    # clamp the index scores at zero, sum over index heads, top-k, then sorted ascending.
    if max_complete:
        group_positions = torch.arange(max_complete, device=device) * compress
        group_slots = torch.div(req_to_token[request_rows.unsqueeze(-1), group_positions.unsqueeze(0)],
                                compress, rounding_mode="floor")
        keys = compressed[group_slots].float()
        scores = torch.einsum("rhd,rgd->rhg", case["index_q"].float(), keys).clamp_min(0).sum(1)
        scores = scores.masked_fill(
            torch.arange(max_complete, device=device).unsqueeze(0) >= complete_tensor.unsqueeze(-1),
            float("-inf"))
        count = min(budget, max_complete)
        selected = scores.topk(count, dim=-1).indices
        sentinel = max_complete if max_complete else 0
        selected = torch.where(selected < complete_tensor.unsqueeze(-1), selected,
                               torch.full_like(selected, sentinel))
    else:
        selected = torch.zeros((len(layout), 0), dtype=torch.long, device=device)
        sentinel = 0
    # The tail group id (== complete) sorts after every selected group; unused slots carry a
    # larger sentinel so the prefix of each row is exactly what this request attends to.
    tail_ids = torch.tensor(complete, dtype=torch.long, device=device).unsqueeze(-1)
    padded = torch.cat((selected, tail_ids), dim=1)
    if int(padded.shape[1]) > 1:
        padded = padded.sort(dim=1).values
    sizes = torch.tensor(group_counts, dtype=torch.long, device=device)
    keep = torch.arange(int(padded.shape[1]), device=device).unsqueeze(0) < sizes.unsqueeze(-1)
    groups = padded[keep]
    if int(groups.numel()) != starts_offsets[-1]:
        raise AssertionError("host group counts and the device selection disagree")

    return dict(meta, groups=groups)


def _select_sparse(case: dict[str, Any], shared: dict[str, Any], budget: int) -> dict[str, Any]:
    """Only page indices are shared. Top-k depends on each layer's indexer weights."""
    keys = case["compressed"][shared["slots"]].float()
    scores = torch.einsum("rhd,rgd->rhg", case["index_q"].float(), keys).clamp_min(0).sum(1)
    selected = scores.masked_fill(shared["invalid"], float("-inf")).topk(budget, dim=-1).indices
    complete = shared["complete"]
    selected = selected.masked_fill(selected >= complete, scores.shape[1])
    # Ascend integer sort may fall back to AiCPU. All IDs including the sentinel
    # are exactly representable in FP32 within this bound.
    unsorted = torch.cat((selected, complete), dim=1)
    if unsorted.device.type == "npu" and scores.shape[1] <= 2**24:
        padded = unsorted.float().sort(dim=1).values.long()
    else:
        padded = unsorted.sort(dim=1).values
    return dict(shared["meta"], groups=padded[shared["req"], shared["col"]])


def chunk_sizes(requests: int) -> list[int]:
    """Request-chunk sizes for one layer: the kernel caps a call at 32 requests."""
    if requests < 1:
        raise ValueError("a decode step needs at least one request")
    full, extra = divmod(requests, MAX_BATCH_REQUESTS)
    return [MAX_BATCH_REQUESTS] * full + ([extra] if extra else [])


def attend(case: dict[str, Any], meta: dict[str, Any], kernel, *, page_size: int,
           keyword_max_groups: bool = True) -> torch.Tensor:
    """Run the split batch kernel over the step, one call per <=32-request chunk.

    ``keyword_max_groups`` matches the resolved solution: the native kernel takes
    ``max_groups=`` (its buffer caps need it), while the definition's per-request reference
    implementation does not accept it. The layer picks this from the selected solution id, so a
    call never relies on catching ``TypeError``.
    """
    query = case["q"]
    outputs: list[torch.Tensor] = []
    start = 0
    for size in meta["chunks"]:
        end = start + size
        offsets = meta["offsets"][start:end + 1]
        group_start = offsets[0]
        group_end = offsets[-1]
        extra = {"max_groups": max(meta["group_counts"][start:end])} if keyword_max_groups else {}
        outputs.append(kernel(
            query[start:end],
            case["key_flat"],
            case["value_flat"],
            meta["page_map"][start:end],
            meta["groups"][group_start:group_end],
            [value - group_start for value in offsets],
            meta["token_counts"][start:end],
            page_size=page_size,
            **extra,
        ))
        start = end
    return torch.cat(outputs, 0) if len(outputs) > 1 else outputs[0]


def expected_calls(requests: int) -> int:
    """Kernel calls one QSA layer spends on a decode step of ``requests`` rows."""
    return len(chunk_sizes(requests))
