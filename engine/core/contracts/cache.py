"""The hierarchical prefix cache's handoff (doc/specs/2026-11-27-hicache.md): how the scheduler's
ledger (``core.state.alloc``) and the workers' host cache (``state.host_cache``) name a checkpoint,
the records on the two streams between them, and the host cache's calls in the worker.

A checkpoint is what the GPU prefix cache keeps at a node: the KV pages of its first ``n`` pages of
tokens, plus any associated slot state after them (recurrent, sliding-window, or none for pure KV). Pages are
named by chained hashes, as SGLang's HiCache names them (``get_hash_str``): the hash of a page
commits to the namespace, the hash of the page before it and the page's tokens, so equal prefixes
get equal names in every engine of one namespace, and a checkpoint is named by its last page's.
"""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol

import msgspec

HASH_BYTES = 32
ROOT = bytes(HASH_BYTES)
"""The parent of a chain's first page."""
COMMANDS = "hicache"
"""The reader of a worker the scheduler host writes ``Command`` records to."""


def replies(rank: int) -> str:
    """The reader of the scheduler host rank ``rank`` writes ``Reply`` records to."""
    return f"hicache.{rank}"


def block_chain_hashes(namespace: str, tokens: Sequence[int], block_size: int, *,
                       parent: bytes | None = None) -> tuple[bytes, ...]:
    """SHA-256 of every whole page of ``tokens`` (a trailing partial page has none), each over the
    namespace, its parent's hash (``ROOT`` for the first, or ``parent`` to continue a chain) and the
    page's tokens as little-endian int64."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    prev = ROOT if parent is None else parent
    if len(prev) != HASH_BYTES:
        raise ValueError(f"a parent hash has {HASH_BYTES} bytes")
    if isinstance(tokens, memoryview) and tokens.format == "q" and tokens.c_contiguous:
        packed = tokens.cast("B")
    else:
        packed = memoryview(array("q", tokens)).cast("B")
    salt = len(namespace.encode()).to_bytes(4, "little") + namespace.encode()
    step = block_size * 8
    out: list[bytes] = []
    for start in range(0, len(packed) - step + 1, step):
        h = hashlib.sha256(salt)
        h.update(prev)
        h.update(packed[start:start + step])
        prev = h.digest()
        out.append(prev)
    return tuple(out)


def checkpoint_key(block_hash: bytes) -> str:
    """The name of the checkpoint whose last page has ``block_hash``."""
    return block_hash.hex()


type Operation = Literal["backup", "restore", "contains", "probe_remote", "fetch_restore", "remove", "clear", "status"]


class Command(msgspec.Struct, frozen=True):
    """Scheduler host -> one worker of a scheduling domain, on the worker's reader ``COMMANDS``.
    Every rank of the domain gets the same command with the same ``request_id``; a command sent again
    (no answer in time) carries the same id, and a worker answers it once.

    - ``backup``: copy checkpoint ``key`` (``items`` the device pages and the slot holding it) into the
      host cache; answered once the copy is there. The device items stay the ledger's and unchanged
      until every rank answered.
    - ``restore``: write checkpoint ``key`` from the host cache into the free device ``items``: the pages
      from ``kv_offset`` on and the slot.
    - ``fetch_restore``: as ``restore``, from the shared store when the host cache does not have it.
    - ``contains`` / ``probe_remote``: which of ``keys`` the host cache / the shared store has.
    - ``remove``: drop ``keys`` from the host cache; ``clear``: drop everything; ``status``: nothing,
      the answer lists what the host cache holds."""

    identity: str
    """The worker's content version the sender believes in (``Reply.identity``); a backup or restore
    planned against another one is refused."""
    operation: Operation
    request_id: int
    key: str = ""
    items: dict[str, list[int]] = {}
    """Device item ids per state kind, as the ledger hands them out."""
    after_sequence: int = 0
    """The answer lists the host cache's changes from this sequence on."""
    keys: list[str] = []
    block_hashes: list[bytes] = []
    """Every page of checkpoint ``key``, the last one's hash being ``key``."""
    kv_offset: int = 0
    """Pages of the checkpoint the device already holds: the page items start there."""


class Change(msgspec.Struct, frozen=True, array_like=True):
    sequence: int
    added: bool
    """The checkpoint entered the host cache; ``False``: it left it."""
    key: str


class Reply(msgspec.Struct, frozen=True):
    """One worker -> the scheduler host, on its reader ``replies(rank)``: the answer to one command."""

    identity: str
    """The host cache's content version: it changes whenever what it held is gone (a new instance,
    other weights, another layout), so the sender drops what it knew of it."""
    ok: bool
    request_id: int
    changes: list[Change] = []
    """What entered or left the host cache from the command's ``after_sequence`` on, in order; with
    ``snapshot``, everything it holds instead."""
    snapshot: bool = False
    oldest_sequence: int = 0
    next_sequence: int = 0
    error: str = ""
    available: list[bool] = []
    """``contains`` / ``probe_remote``: one per key of the command."""


class HostCache(Protocol):
    """``state.host_cache@1``: the worker's host cache. ``executors.pytorch`` attaches its state
    stores; ``core.worker`` polls it from the loop and lets it finish its copies before a pause."""

    def attach_stores(self, stores: Mapping[str, Any], states: Sequence[Any],
                      synchronize: Callable[[], None]) -> Callable[[], None]:
        """Copy from and into ``stores`` (``StateStore`` per kind, the model's ``StateDecl`` records);
        returns the detach, which waits for the copies that use them."""
        ...

    def poll(self) -> None:
        """Take commands, finish copies and transfers that are done, answer; never waits."""
        ...

    def quiesce(self) -> None:
        """Every copy between the device and the host has finished."""
        ...
