"""The state description a model hands to storage and accounting.

Keep this to current handoff data. Allocator policies and future model-specific
fields belong to their implementation until a concrete consumer needs them.
"""

from __future__ import annotations

from typing import Literal

import msgspec

type Lifetime = Literal["request", "slot"]
"""Paged items per request, or one fixed-size item per request."""

type CheckpointMode = Literal["auto", "track", "snapshot"]
"""How a slot state kind checkpoints for prefix reuse:

- ``track``: the layer kernel writes intermediate state at ``checkpoint_align`` boundaries
  (``StateTrack``).
- ``snapshot``: a full slot copy at the end of a page-aligned chunk (``StateCopy(after)``), or
  mid-chunk ``StateTrack`` when the chunk extends past the checkpoint boundary.
- ``auto``: infer from ``checkpoint_align`` (or legacy kind defaults for 0.1.0 packages).
"""


class StateDecl(msgspec.Struct, frozen=True):
    """What one layer stores. The model declares these; the storage unit allocates from them,
    and the ledger's internal per-kind pool accounts by the same declaration."""

    kind: str
    """The state kind shared by storage and ledger pools, e.g. ``kv.paged`` or a recurrent slot kind."""
    layer: int
    tensors: dict[str, tuple[tuple[int, ...], str]]
    """Per item: name -> (shape, dtype); e.g. ``{"k": ((16, 4, 256), "bf16"), "v": ...}``. The
    layout inside a shape (page size, NHD or HND) is chosen by the kernel side (§5.5)."""
    lifetime: Lifetime
    tokens_per_item: int = 0
    """Page size for request items; 0 for slots."""
    snapshot_every: int = 0
    """Tokens between snapshots kept for prefix reuse; 0 = none."""
    checkpoint_align: int = 0
    """Token alignment for in-chunk slot state tracking (e.g. 64 for chunked linear attention);
    0 = page-aligned (or legacy default under ``checkpoint_mode = "auto"``)."""
    checkpoint_mode: CheckpointMode = "auto"
    """Prefix-cache checkpointing strategy for slot kinds."""
    slots_per_request: int = 0
    """Slot reservation budget multiplier for prefix-cached ``max_requests``; 0 uses the ledger default."""
