# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Prefix caching ledger over one paged state kind and zero or one per-request slot kind.

Supports both pure paged KV models (no slot state) and hybrid paged + slot architectures
(recurrent/linear-attention or sliding-window slots, configured via ``StateDecl.checkpoint_mode``
and ``StateDecl.checkpoint_align``). Adapted from SGLang's unified radix cache with the
``extra_buffer`` strategy (e838360, LICENSE.sglang; doc/specs/prefix-cache.md).
"""

from __future__ import annotations

import heapq
import itertools
import math
import sys
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from core.contracts.ledger import Admitted, Reserved
from core.contracts.state import StateDecl

from .pool import Free

TOKEN_BYTES = 8  # ledger token IDs are wire-format signed int64
DEFAULT_KV_KIND = "kv.paged"
STATES_PER_REQUEST = 3
"""Default slot budget multiplier (running + cached states per concurrent request)."""
TRACKING_SLOTS = 2
"""Ping-pong tracking slots per request for one step of overlap."""

# Backward-compatibility defaults for 0.1.0 model packages whose StateDecl omits
# ``checkpoint_mode`` / ``checkpoint_align``. New models should set them explicitly.
_LEGACY_SLOT_DEFAULTS: Mapping[str, tuple[Literal["track", "snapshot"], int]] = MappingProxyType({
    "gdn.slots": ("track", 64),
    "swa.slots": ("snapshot", 0),
})


class Node:
    __slots__ = ("key", "pages", "state", "children", "parent", "kv_lock", "state_lock", "access", "depth", "alive")

    def __init__(self, key: bytes, pages: list[int], parent: Node | None, depth: int) -> None:
        self.key, self.pages, self.parent, self.depth = key, pages, parent, depth
        self.state: int | None = None
        self.children: dict[bytes, Node] = {}
        self.kv_lock = 0
        """Requests anchored here or below (paged lock on the path)."""
        self.state_lock = 0
        """Requests anchored here (slot state lock on the node)."""
        self.access = 0
        self.alive = True

    def __lt__(self, other: Node) -> bool:
        return self.access < other.access


@dataclass
class Match:
    node: Node
    """The deepest node with a state on the path: where a request starts (the root: nowhere)."""
    kv: int
    """Tokens of KV the tree holds for the key, a multiple of the page."""

    @property
    def prefix(self) -> int:
        return self.node.depth


@dataclass
class Inserted:
    node: Node
    dups: set[int]
    """Indexes of the given pages where the tree already had other pages."""
    state_existed: bool


class RadixTree:
    def __init__(self, page: int, max_states_per_path: int = -1, *, require_state: bool = True) -> None:
        self.page, self.max_states_per_path = page, max_states_per_path
        self.require_state = require_state
        self.page_bytes = page * TOKEN_BYTES
        self.root = Node(b"", [], None, 0)
        self.root.kv_lock = 1  # never evicted
        self.clock = itertools.count(1)
        self.version = 0
        """Bumped on every change a match could see."""
        self.insert_version = 0
        """Bumped whenever a node or state enters the tree."""
        self.freed_states: list[int] = []
        """States evicted by ``max_states_per_path`` on a path, for the ledger to free."""

    # ---------------------------------------------------------------- reading

    @staticmethod
    def _packed(tokens: Sequence[int]) -> memoryview:
        # Requests already hold the wire column as a contiguous view of signed int64.
        if isinstance(tokens, memoryview) and tokens.format == "q" and tokens.c_contiguous:
            return tokens.cast("B")
        return memoryview(array("q", tokens)).cast("B")

    def _child_key(self, packed: memoryview, at: int) -> bytes:
        start = at * TOKEN_BYTES
        return bytes(packed[start:start + self.page_bytes])

    def _shared(self, key: bytes, packed: memoryview, at: int) -> int:
        """Longest common prefix in whole pages. bytes.startswith compares contiguous buffers in C."""
        start = at * TOKEN_BYTES
        pages = min(len(key), len(packed) - start) // self.page_bytes
        if key.startswith(packed[start:start + pages * self.page_bytes]):
            return pages * self.page
        lo, hi = 0, pages - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            offset = lo * self.page_bytes
            if key.startswith(packed[start + offset:start + mid * self.page_bytes], offset):
                lo = mid
            else:
                hi = mid - 1
        return lo * self.page

    def match(self, tokens: Sequence[int], *, start: Node | None = None) -> Match:
        """The deepest reusable node within ``tokens`` (whole pages), and how far the KV goes."""
        if (start is not None and start is not self.root and start.alive
                and (not self.require_state or start.state is not None) and start.depth <= len(tokens)):
            node, base, best = start, start.depth, start
        else:
            node, base, best = self.root, 0, self.root
        rem = len(tokens) - base
        if rem < self.page or not node.children:
            return Match(best, best.depth)
        tail = tokens[base:] if base else tokens
        packed = self._packed(tail)
        rel, kv = 0, base
        while rel + self.page <= rem:
            child = node.children.get(self._child_key(packed, rel))
            if child is None:
                break
            shared = self._shared(child.key, packed, rel)
            kv = base + rel + shared
            if shared * TOKEN_BYTES < len(child.key):
                break
            node, rel = child, rel + shared
            if not self.require_state or node.state is not None:
                best = node
        return Match(best, max(kv, best.depth))

    def split_at(self, parent: Node, tokens: Sequence[int], target_depth: int) -> Node:
        """For pure-KV reuse: split a child edge under ``parent`` so an exact node exists at ``target_depth``."""
        assert target_depth > parent.depth and target_depth % self.page == 0
        packed = self._packed(tokens[parent.depth:target_depth])
        child = parent.children.get(self._child_key(packed, 0))
        if child is None:
            return parent
        need = target_depth - parent.depth
        shared = self._shared(child.key, packed, 0)
        if shared < need:
            return parent
        if need * TOKEN_BYTES == len(child.key):
            return child
        return self._split(child, need)

    def path(self, node: Node) -> list[Node]:
        out: list[Node] = []
        while node is not self.root:
            out.append(node)
            assert node.parent is not None
            node = node.parent
        return out[::-1]

    def pages_to(self, node: Node) -> list[int]:
        return [p for n in self.path(node) for p in n.pages]

    def touch(self, node: Node) -> None:
        now = next(self.clock)
        for n in self.path(node):
            n.access = now

    # ---------------------------------------------------------------- locks

    def lock(self, node: Node) -> None:
        for n in self.path(node):
            n.kv_lock += 1
        if self.require_state:
            node.state_lock += node is not self.root

    def unlock(self, node: Node) -> None:
        for n in self.path(node):
            assert n.kv_lock > 0, "unlocking a node not locked"
            n.kv_lock -= 1
        if self.require_state and node is not self.root:
            assert node.state_lock > 0
            node.state_lock -= 1

    # ---------------------------------------------------------------- writing

    def _split(self, child: Node, at: int) -> Node:
        """``_split_node``: ``child`` keeps its end (and its state); a new node takes its first ``at``
        tokens."""
        parent = child.parent
        cut = at * TOKEN_BYTES
        assert parent is not None and 0 < cut < len(child.key) and at % self.page == 0
        depth = child.depth - len(child.pages) * self.page + at
        top = Node(child.key[:cut], child.pages[:at // self.page], parent, depth)
        top.kv_lock, top.access = child.kv_lock, child.access
        parent.children[child.key[:self.page_bytes]] = top
        child.key, child.pages, child.parent = child.key[cut:], child.pages[at // self.page:], top
        top.children[child.key[:self.page_bytes]] = child
        self.version += 1
        return top

    def insert(self, tokens: Sequence[int], pages: Sequence[int], state: int | None = None, *,
               anchor: Node | None = None) -> Inserted:
        """``insert`` of ``tokens`` (whole pages) with the request's ``pages``, and optional ``state`` at the
        end (``commit_insert_component_data``)."""
        assert len(tokens) % self.page == 0 and len(pages) == len(tokens) // self.page and tokens
        node = self.root if anchor is None else anchor
        base_at = node.depth
        tail_tokens = tokens[base_at:]
        tail_pages = pages[base_at // self.page:]
        packed = self._packed(tail_tokens)
        rel, rel_len = 0, len(tail_tokens)
        dups: set[int] = set()
        now = next(self.clock)
        for ancestor in self.path(node):
            ancestor.access = now
        created = False
        while rel < rel_len:
            child = node.children.get(self._child_key(packed, rel))
            if child is None:
                child = Node(bytes(packed[rel * TOKEN_BYTES:]), list(tail_pages[rel // self.page:]), node, len(tokens))
                node.children[child.key[:self.page_bytes]] = child
                created = True
                rel = rel_len
            else:
                shared = self._shared(child.key, packed, rel)
                if shared * TOKEN_BYTES < len(child.key):
                    child = self._split(child, shared)
                    created = True
                offset = rel // self.page
                incoming = tail_pages[offset:offset + len(child.pages)]
                if child.pages != incoming:
                    dups.update((base_at + rel) // self.page + i
                                for i, (p, q) in enumerate(zip(child.pages, incoming, strict=True)) if p != q)
                rel += shared
            child.access = now
            node = child
        if state is None:
            existed = not created
        else:
            existed = node.state is not None
            if not existed:
                node.state = state
                self._cap_states(node)
        self.version += 1
        self.insert_version += 1
        return Inserted(node, dups, existed)

    def _cap_states(self, tail: Node) -> None:
        """``_evict_excess_path_states``: past ``mamba_max_states_per_path`` states on the path,
        the shallowest ones go, but not the tail, a fork, a locked node or a leaf."""
        cap = self.max_states_per_path
        if cap < 0:
            return
        holders = [n for n in self.path(tail) if n.state is not None]
        excess = len(holders) - cap
        for n in holders:
            if excess <= 0 or n is tail:
                break
            if n.state_lock or len(n.children) != 1:
                continue
            self.freed_states.append(n.state)  # type: ignore[arg-type]
            n.state = None
            self.version += 1
            excess -= 1

    # ---------------------------------------------------------------- eviction

    def _evictable_leaf(self, n: Node) -> bool:
        return n is not self.root and not n.children and n.kv_lock == 0

    def _drop_leaf(self, n: Node, pages: list[int], states: list[int]) -> None:
        pages.extend(n.pages)
        if n.state is not None:
            states.append(n.state)
            n.state = None
        n.alive = False
        assert n.parent is not None
        del n.parent.children[n.key[:self.page_bytes]]
        self.version += 1

    def evict_pages(self, want: int) -> tuple[list[int], list[int]]:
        """Pages (and the states of the leaves they leave) of least recently used unlocked leaves,
        until ``want`` pages are out or none is left."""
        pages: list[int] = []
        states: list[int] = []
        heap = [n for n in self._nodes() if self._evictable_leaf(n)]
        heapq.heapify(heap)
        while heap and len(pages) < want:
            n = heapq.heappop(heap)
            self._drop_leaf(n, pages, states)
            parent = n.parent
            if parent is not None and self._evictable_leaf(parent):
                heapq.heappush(heap, parent)
        return pages, states

    def evict_states(self, want: int) -> tuple[list[int], list[int]]:
        """States of least recently used unlocked nodes: a leaf goes whole, a node inside the tree
        keeps its KV (a tombstone)."""
        pages: list[int] = []
        states: list[int] = []
        heap = [n for n in self._nodes() if n.state is not None and n.state_lock == 0]
        heapq.heapify(heap)
        while heap and len(states) < want:
            n = heapq.heappop(heap)
            if self._evictable_leaf(n):
                self._drop_leaf(n, pages, states)
            else:
                states.append(n.state)  # type: ignore[arg-type]
                n.state = None
                self.version += 1
        return pages, states

    def _nodes(self) -> list[Node]:
        out: list[Node] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(n.children.values())
        return out

    def held(self) -> tuple[list[int], list[int]]:
        """Every page and state the tree holds."""
        nodes = self._nodes()
        return [p for n in nodes for p in n.pages], [n.state for n in nodes if n.state is not None]


@dataclass
class Holding:
    prompt: int
    pages: list[int]
    own: set[int]
    """Pages it gives back at its end: those the tree does not hold."""
    run: int | None
    track: list[int]
    anchor: Node
    """The node it holds locked: its matched prefix, then the end of what it inserted."""
    restore_from: Node | None
    """Locked until its state is in ``run``."""
    position: int
    branching: int | None
    next_idx: int = 0
    last_idx: int = 1
    last_seqlen: int | None = None
    prev_seqlen: int | None = None
    restore_step: int | None = None
    restored: bool = True
    committed: int = 0
    """Tokens computed, as the retired steps say: ``position`` runs ahead of it by the steps in
    flight, and by the drafts a speculative step may not accept (doc/specs/mtp.md)."""


@dataclass
class Reservation:
    previous: int
    admission: bool = False
    pages: list[int] = field(default_factory=list[int])
    track: tuple[int, int] | None = None
    decode: bool = False
    restore: bool = False
    upto: int = 0
    speculative: bool = False


@dataclass(eq=False)
class Lease:
    """What the lower tiers of the cache hold here outside any request (``hierarchy.py``): ``node``
    locked (a checkpoint being copied to the host, or the prefix a restore continues), and pages and a
    slot taken for a restore's checkpoint, which enter the tree with it (``graft``) or go back."""

    node: Node
    pages: list[int]
    slot: int | None


class RadixLedger:
    """Prefix-caching ledger over one paged state kind and zero or one per-request slot kind."""

    def __init__(self, declarations: Sequence[StateDecl], *, track_interval: int = 256,
                 max_states_per_path: int = -1, replay_tokens: int = 1) -> None:
        if replay_tokens < 1:
            raise ValueError("alloc.prefix_replay_tokens must be positive")
        self.replay_tokens = replay_tokens
        if not declarations or any(d.snapshot_every for d in declarations):
            raise ValueError("the prefix cache (alloc.radix_cache) requires one paged state kind and at most one slot "
                             "kind with snapshot_every = 0: set alloc.radix_cache = false")
        by_kind: dict[str, list[StateDecl]] = {}
        for d in declarations:
            by_kind.setdefault(d.kind, []).append(d)
        if any(len({d.lifetime for d in ds}) != 1 for ds in by_kind.values()):
            raise ValueError("declarations of one state kind must share one lifetime")
        paged_kinds = [k for k, ds in by_kind.items() if ds[0].lifetime == "request"]
        slot_kinds = [k for k, ds in by_kind.items() if ds[0].lifetime == "slot"]
        if len(paged_kinds) != 1 or len(slot_kinds) > 1:
            kinds = sorted({(d.kind, d.lifetime) for d in declarations})
            raise ValueError(f"the prefix cache (alloc.radix_cache) requires one paged kind and at most one slot kind; "
                             f"the model declares {kinds}: set alloc.radix_cache = false")
        self.kv_kind: str = paged_kinds[0]
        self.slot_kind: str | None = slot_kinds[0] if slot_kinds else None
        pages = {d.tokens_per_item for d in by_kind[self.kv_kind]}
        if len(pages) != 1 or min(pages) <= 0:
            raise ValueError(f"{self.kv_kind} layers must share one positive page size")
        if track_interval <= 0 or max_states_per_path == 0 or max_states_per_path < -1:
            raise ValueError("alloc.mamba_track_interval must be positive, alloc.mamba_max_states_per_path -1 "
                             "(no limit) or positive")
        self.page = pages.pop()
        self.checkpoint_mode: Literal["none", "track", "snapshot"] = "none"
        self.slots_per_request = STATES_PER_REQUEST + TRACKING_SLOTS
        if self.slot_kind is not None:
            slot_decls = by_kind[self.slot_kind]
            modes = {d.checkpoint_mode for d in slot_decls}
            aligns = {d.checkpoint_align for d in slot_decls}
            budgets = {d.slots_per_request for d in slot_decls}
            if len(modes) != 1 or len(aligns) != 1 or len(budgets) != 1:
                raise ValueError(f"{self.slot_kind} layers must agree on checkpoint_mode, checkpoint_align, and "
                                 "slots_per_request")
            decl_mode = modes.pop()
            decl_align = aligns.pop()
            decl_budget = budgets.pop()
            if decl_align < 0 or decl_budget < 0:
                raise ValueError(f"{self.slot_kind}: checkpoint_align and slots_per_request must be >= 0")
            if decl_budget:
                min_slots = 1 + TRACKING_SLOTS
                if decl_budget < min_slots:
                    raise ValueError(f"{self.slot_kind}: slots_per_request = {decl_budget} must be >= {min_slots}")
                self.slots_per_request = decl_budget
            if decl_mode == "auto":
                if decl_align > 0:
                    mode: Literal["track", "snapshot"] = "track"
                    align = decl_align
                elif self.slot_kind in _LEGACY_SLOT_DEFAULTS:
                    mode, align = _LEGACY_SLOT_DEFAULTS[self.slot_kind]
                else:
                    mode, align = "snapshot", 0
            elif decl_mode == "track":
                mode = "track"
                align = decl_align
            elif decl_mode == "snapshot":
                mode = "snapshot"
                align = decl_align
            else:
                raise ValueError(f"{self.slot_kind}: unsupported checkpoint_mode {decl_mode!r}")
            self.checkpoint_mode = mode
            if mode == "track":
                align = align or self.page
                if max(align, self.page) % min(align, self.page):
                    raise ValueError(f"page_size = {self.page}: with the prefix cache, it or {self.slot_kind}'s "
                                     f"checkpoint alignment ({align}) must divide the other, or alloc.radix_cache = false")
                if track_interval % self.page:
                    raise ValueError(f"alloc.mamba_track_interval = {track_interval} must be a multiple of "
                                     f"page_size = {self.page}")
                self.chunk = max(align, self.page)
            else:
                self.chunk = self.page
        else:
            self.chunk = self.page
        self.grid = math.lcm(self.chunk, self.page)
        self.decode_grid = math.lcm(self.grid, track_interval) if self.slot_kind is not None else self.page
        self.max_states_per_path = max_states_per_path
        self.matches: dict[int, tuple[int, int, Match]] = {}
        """``(tree.version, tree.insert_version, Match)`` of the requests still waiting."""
        self.tree = self._new_tree()
        kinds_list = [self.kv_kind] + ([self.slot_kind] if self.slot_kind is not None else [])
        self.capacity: dict[str, int] = {k: 0 for k in kinds_list}
        self.free: dict[str, Free] = {k: Free() for k in kinds_list}
        self.holdings: dict[int, Holding] = {}
        self.reservations: dict[tuple[int, int], Reservation] = {}
        self.releases: dict[int, tuple[int, Sequence[int]]] = {}
        self.leases: list[Lease] = []
        self.retired = -1
        self.ready = False
        self.stale = False
        """Flushed while requests held items: no match, nothing kept, until the last one ended."""
        self.on_insert: Callable[[int, Node, Sequence[int]], None] | None = None
        """Told of every checkpoint that enters the tree from a request: the request, its node and the
        tokens up to it (the host tier backs it up)."""

    def _new_tree(self) -> RadixTree:
        self.matches.clear()  # a new tree counts its versions from 0 again
        return RadixTree(self.page, self.max_states_per_path, require_state=self.slot_kind is not None)

    @property
    def align(self) -> int:
        return self.page

    def prefill_end(self, start: int, end: int, prompt_len: int) -> int:
        return end

    @property
    def max_requests(self) -> int | None:
        if self.slot_kind is None:
            return None
        return self.capacity[self.slot_kind] // self.slots_per_request

    def _count(self, tokens: int) -> int:
        return (tokens + self.page - 1) // self.page

    # ---------------------------------------------------------------- capacity

    def set_capacity(self, items: Mapping[str, int]) -> None:
        expected = {self.kv_kind} | ({self.slot_kind} if self.slot_kind is not None else set())
        if set(items) != expected:
            raise ValueError(f"capacities for {sorted(items)}, but the declared kinds are {sorted(expected)}")
        if self.ready and dict(items) == self.capacity:
            return  # an idle worker says it again
        if not (self.holdings or self.reservations or self.releases or self.leases):
            # Every item is free again, so none needs listing; the tree's go with them.
            self.tree = self._new_tree()
            self.free = {kind: Free(n) for kind, n in items.items()}
        else:
            for kind, n in items.items():
                if n < self.capacity[kind]:
                    raise ValueError("a state pool shrinks only while it holds nothing")
                self.free[kind].extend(range(self.capacity[kind], n))
        self.capacity = dict(items)
        self.ready = True
        if self.slot_kind is not None:
            cap = self.max_requests
            print(f"core.state.alloc: prefix cache on, {items[self.slot_kind]} {self.slot_kind} for at most {cap} "
                  f"requests at once ({self.slots_per_request} per request)", file=sys.stderr,
                  flush=True)
        else:
            print(f"core.state.alloc: prefix cache on (paged only: {items[self.kv_kind]} {self.kv_kind} pages)",
                  file=sys.stderr, flush=True)

    def flush(self) -> None:
        self.stale = True
        self.matches.clear()
        self._flush_if_idle()

    def _flush_if_idle(self) -> None:
        if self.stale and not (self.holdings or self.reservations or self.releases or self.leases):
            self.tree = self._new_tree()
            self.free = {kind: Free(n) for kind, n in self.capacity.items()}
            self.stale = False

    def fits(self, tokens: int) -> bool:
        if not self.ready or self._count(tokens) > self.capacity[self.kv_kind]:
            return False
        if self.slot_kind is None:
            return True
        return 1 + TRACKING_SLOTS <= self.capacity[self.slot_kind] and bool(self.max_requests)

    # ---------------------------------------------------------------- items

    def _take(self, kind: str, n: int) -> list[int] | None:
        """``evict_for_alloc``, then ``n`` items, or none at all."""
        free = self.free[kind]
        if len(free) < n:
            if kind == self.kv_kind:
                pages, states = self.tree.evict_pages(n - len(free))
            else:
                pages, states = self.tree.evict_states(n - len(free))
            self.free[self.kv_kind].extend(pages)
            if self.slot_kind is not None and states:
                self.free[self.slot_kind].extend(states)
        if len(free) < n:
            return None
        return [free.pop() for _ in range(n)]

    def _flush_capped(self) -> None:
        if self.tree.freed_states:
            if self.slot_kind is not None:
                self.free[self.slot_kind].extend(self.tree.freed_states)
            self.tree.freed_states.clear()

    def _limit(self, prompt: Sequence[int]) -> Sequence[int]:
        """``_compute_max_prefix_len``: at least replay_tokens remain to compute."""
        return prompt[:max(0, len(prompt) - self.replay_tokens) // self.page * self.page]

    def _resolve_match(self, request: int, prompt: Sequence[int]) -> Match:
        if self.stale:
            m = Match(self.tree.root, 0)
            self.matches[request] = (self.tree.version, self.tree.insert_version, m)
            return m
        cached = self.matches.get(request)
        start: Node | None = None
        if cached is not None:
            v_tree, v_ins, prev = cached
            if v_tree == self.tree.version:
                return prev
            node_valid = (prev.node is self.tree.root
                          or (prev.node.alive and (self.slot_kind is None or prev.node.state is not None)))
            if node_valid and v_ins == self.tree.insert_version and prev.kv == prev.node.depth:
                self.matches[request] = (self.tree.version, self.tree.insert_version, prev)
                return prev
            if node_valid and prev.node is not self.tree.root:
                start = prev.node
        m = self.tree.match(self._limit(prompt), start=start)
        self.matches[request] = (self.tree.version, self.tree.insert_version, m)
        return m

    def match(self, request: int, prompt: Sequence[int]) -> int:
        m = self._resolve_match(request, prompt)
        return m.kv if self.slot_kind is None else m.prefix

    def admit(self, request: int, prompt: Sequence[int], tokens: int, step: int) -> Admitted | None:
        if request in self.holdings:
            raise ValueError("request already admitted")
        cap = self.max_requests
        if cap is not None and len(self.holdings) >= cap:
            return None
        m = self._resolve_match(request, prompt)
        anchor = m.node
        if self.slot_kind is None and m.kv > anchor.depth:
            anchor = self.tree.split_at(anchor, self._limit(prompt), m.kv)
        prefix = anchor.depth
        self.tree.lock(anchor)  # before anything is taken: eviction must not take the prefix
        prefix_pages = self.tree.pages_to(anchor)
        pages = self._take(self.kv_kind, max(0, self._count(tokens) - len(prefix_pages)))
        if self.slot_kind is not None:
            slots = self._take(self.slot_kind, 1 + TRACKING_SLOTS) if pages is not None else None
        else:
            slots = []
        if pages is None or slots is None:
            self.free[self.kv_kind].extend(pages or [])
            self.tree.unlock(anchor)
            return None
        self.tree.touch(anchor)
        self.matches.pop(request, None)  # no longer waiting
        aligned = m.kv // self.grid * self.grid
        hit = self.slot_kind is not None and anchor is not self.tree.root
        if hit:
            self.tree.lock(anchor)  # the restore source, until the state is copied
        run_slot = slots[0] if self.slot_kind is not None else None
        track_slots = slots[1:] if self.slot_kind is not None else []
        self.holdings[request] = Holding(
            len(prompt), [*prefix_pages, *pages], set(pages), run_slot, track_slots, anchor,
            anchor if hit else None, prefix, aligned if aligned > prefix else None, restored=not hit,
            committed=prefix)
        self.reservations[step, request] = Reservation(prefix, admission=True)
        out_items: dict[str, list[int]] = {self.kv_kind: [*prefix_pages, *pages]}
        if self.slot_kind is not None:
            assert run_slot is not None
            out_items[self.slot_kind] = [run_slot]
        return Admitted(prefix, out_items)

    def _track(self, h: Holding, start: int, upto: int) -> tuple[int, bool] | None:
        """Where this step's state enters the tree, if it does, and whether it decodes."""
        if self.slot_kind is None:
            return None
        if start >= h.prompt:  # prepare_for_decode
            return (upto, True) if upto % self.decode_grid == 0 else None
        if self.checkpoint_mode == "snapshot":
            bound = min(upto, max(0, h.prompt - self.replay_tokens))
            at = bound // self.page * self.page
            return (at, False) if at > start else None
        n = upto - start
        if n < self.grid:
            return None
        at = start + n // self.grid * self.grid
        b = h.branching
        if b is not None and start < b < upto and (b - start) % self.chunk == 0:
            at = b  # the branching point is in this chunk: track it there
        return at, False

    def reserve(self, request: int, upto: int, step: int, speculative: bool = False) -> Reserved | None:
        h = self.holdings[request]
        r = self.reservations.setdefault((step, request), Reservation(h.position))
        r.upto, r.speculative = upto, speculative
        start = h.position
        added = self._take(self.kv_kind, max(0, self._count(upto) - len(h.pages)))
        if added is None:
            self.cancel(request, step)
            return None
        h.pages.extend(added)
        h.own.update(added)
        r.pages.extend(added)
        restore: dict[str, tuple[int, int]] = {}
        track: dict[str, tuple[int, int]] = {}
        snapshot: tuple[tuple[str, int, int], ...] = ()
        if self.slot_kind is not None:
            assert h.run is not None
            if not h.restored and h.restore_step is None:
                assert h.restore_from is not None and h.restore_from.state is not None
                restore[self.slot_kind] = (h.restore_from.state, h.run)
                h.restore_step, r.restore = step, True
            if speculative:
                track[self.slot_kind] = (h.track[h.next_idx], -self.decode_grid)
                r.track, r.decode = (h.next_idx, -self.decode_grid), True
                where = None
            else:
                where = self._track(h, start, upto)
            if where is not None:
                idx = h.next_idx
                if self.checkpoint_mode == "snapshot" and where[0] == upto:
                    snapshot = ((self.slot_kind, h.run, h.track[idx]),)
                else:
                    track[self.slot_kind] = (h.track[idx], where[0])
                r.track, r.decode = (idx, where[0]), where[1]
                h.next_idx = 1 - idx
        h.position = upto
        return Reserved({self.kv_kind: added} if added else {}, restore, track, snapshot)

    def items(self, request: int) -> dict[str, list[int]]:
        h = self.holdings[request]
        out = {self.kv_kind: list(h.pages)}
        if self.slot_kind is not None:
            assert h.run is not None
            out[self.slot_kind] = [h.run]
        return out

    def cancel(self, request: int, step: int) -> None:
        h = self.holdings.get(request)
        r = self.reservations.pop((step, request), None)
        if h is None or r is None:
            return
        if r.admission:
            self._drop(request, h)
            return
        self.free[self.kv_kind].extend(r.pages)
        h.own.difference_update(r.pages)
        del h.pages[len(h.pages) - len(r.pages):]
        h.position = r.previous
        if r.track is not None:
            h.next_idx = r.track[0]
        if r.restore:
            h.restore_step = None

    def _drop(self, request: int, h: Holding) -> None:
        """Everything the request holds goes back; nothing enters the tree."""
        self.free[self.kv_kind].extend(h.own)
        if self.slot_kind is not None:
            assert h.run is not None
            self.free[self.slot_kind].extend([h.run, *h.track])
        self.tree.unlock(h.anchor)
        if h.restore_from is not None:
            self.tree.unlock(h.restore_from)
        del self.holdings[request]
        for key in [k for k in self.reservations if k[1] == request]:
            del self.reservations[key]
        self._flush_if_idle()

    def retire(self, step: int, ran: bool = True, advanced: Mapping[int, int] | None = None) -> None:
        missing = [request for (epoch, request), r in self.reservations.items()
                   if epoch == step and ran and r.speculative and (advanced is None or request not in advanced)]
        if missing:  # before anything changes
            raise ValueError(f"speculative step {step} retired without the accepted length of requests {missing}")
        for key, r in list(self.reservations.items()):
            epoch, request = key
            if epoch != step:
                continue
            del self.reservations[key]
            h = self.holdings[request]
            if ran and r.speculative:
                assert advanced is not None
                start, end = h.committed, h.committed + advanced[request]
                if r.track is not None and start // self.decode_grid != end // self.decode_grid:
                    h.prev_seqlen = h.last_seqlen
                    h.last_seqlen, h.last_idx = end // self.decode_grid * self.decode_grid, r.track[0]
                    h.next_idx = 1 - r.track[0]
                h.committed = end
                if r.restore:
                    h.restored = True
                    self._restored(h)
            elif ran:
                if r.track is not None:  # TrackingAdvance
                    if r.decode:
                        h.prev_seqlen = h.last_seqlen
                    h.last_seqlen, h.last_idx = r.track[1], r.track[0]
                if r.restore:
                    h.restored = True
                    self._restored(h)
                if r.upto:  # an admission's own reservation has none until its first chunk is reserved
                    h.committed = r.upto
            else:
                h.position = min(h.position, r.previous)
                if r.track is not None and not r.speculative:
                    h.next_idx = 1 - h.last_idx
                if r.restore:
                    h.restore_step = None
        self.retired = max(self.retired, step)
        self._finish_ready()

    def _restored(self, h: Holding) -> None:
        if h.restore_from is not None:
            self.tree.unlock(h.restore_from)
            h.restore_from = None

    # ---------------------------------------------------------------- into the tree

    def _insert(self, request: int, h: Holding, tokens: Sequence[int], length: int, state: int | None) -> bool:
        """``checkpoint_into_tree`` of ``tokens[:length]`` with optional ``state`` at its end. Returns
        whether the tree took ``state`` (or inserted pages when ``state`` is ``None``)."""
        anchor = h.anchor if h.anchor.depth <= length else self.tree.root
        pages = h.pages[:length // self.page]
        got = self.tree.insert(tokens[:length], pages, state, anchor=anchor)
        self._flush_capped()
        first_page = anchor.depth // self.page
        if got.dups:
            h.own.difference_update(pages[i] for i in range(first_page, len(pages)) if i not in got.dups)
        else:
            h.own.difference_update(pages[first_page:])
        self.tree.lock(got.node)
        self.tree.unlock(h.anchor)
        h.anchor = got.node
        if not got.state_existed and self.on_insert is not None:
            self.on_insert(request, got.node, tokens[:length])
        return not got.state_existed

    def commit(self, request: int, prompt: Sequence[int]) -> None:
        h = self.holdings.get(request)
        if h is None or request in self.releases or self.stale:
            return
        if self.slot_kind is None:
            length = min(h.committed, len(prompt)) // self.page * self.page
            if length > h.anchor.depth:
                self._insert(request, h, prompt, length, None)
            return
        length, h.last_seqlen, h.prev_seqlen = h.last_seqlen, None, None
        if length is None or length > h.position or not h.restored:
            return
        assert length % self.page == 0, f"a tracked state at {length}, not on a page"
        new = self._take(self.slot_kind, 1)  # donate_tracking_slot
        if new is None:
            return
        donated, h.track[h.last_idx] = h.track[h.last_idx], new[0]
        if not self._insert(request, h, prompt, length, donated):
            self.free[self.slot_kind].extend([donated])

    def restart(self, request: int) -> bool:
        """The cache's pages where the request has its own, the root its anchor, nothing to restore:
        as admitted without a hit. Steps still in flight for it retire as not run (the new worker
        refuses them), which leaves its position at 0."""
        h = self.holdings.get(request)
        if h is None:
            return False
        shared = [i for i, p in enumerate(h.pages) if p not in h.own]
        fresh = self._take(self.kv_kind, len(shared))  # the anchor is still locked: its pages are not evicted
        if fresh is None:
            return False
        for i, p in zip(shared, fresh, strict=True):
            h.pages[i] = p
        h.own.update(fresh)
        self.tree.unlock(h.anchor)
        self._restored(h)
        h.anchor = self.tree.root
        self.tree.lock(h.anchor)
        h.position, h.branching, h.restored, h.restore_step = 0, None, True, None
        h.last_seqlen = h.prev_seqlen = None
        h.committed = 0
        return True

    def release(self, request: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        self.matches.pop(request, None)  # it may end while still waiting
        if request not in self.holdings:
            return
        if last_step <= self.retired and not any(k[1] == request for k in self.reservations):
            self._finish(request, tokens)
            return
        held: Sequence[int] = (tokens if isinstance(tokens, tuple) or (isinstance(tokens, memoryview) and tokens.readonly)
                               else memoryview(array("q", tokens)))
        self.releases[request] = (last_step, held)
        self._finish_ready()

    def _finish_ready(self) -> None:
        for request, (last, tokens) in list(self.releases.items()):
            if last > self.retired or any(k[1] == request for k in self.reservations):
                continue
            del self.releases[request]
            self._finish(request, tokens)

    def _finish(self, request: int, tokens: Sequence[int]) -> None:
        """``release_kv_cache`` with ``checkpoint``: the request's last cached prefix enters the tree;
        everything else goes back."""
        h = self.holdings[request]
        keep: int | None = None
        if self.slot_kind is None:
            length = min(h.committed, len(tokens)) // self.page * self.page
            if not self.stale and length > h.anchor.depth:
                self._insert(request, h, tokens, length, None)
        else:
            checkpoint = self._finished_checkpoint(h, len(tokens)) if h.restored and not self.stale else None
            if checkpoint is not None and checkpoint[0] > 0:
                length, idx = checkpoint
                if self._insert(request, h, tokens, length, h.track[idx]):
                    keep = idx
        self.free[self.kv_kind].extend(h.own)
        if self.slot_kind is not None:
            assert h.run is not None
            self.free[self.slot_kind].extend([h.run, *(s for i, s in enumerate(h.track) if i != keep)])
        self.tree.unlock(h.anchor)
        self._restored(h)
        del self.holdings[request]
        self._flush_if_idle()

    def _finished_checkpoint(self, h: Holding, length: int) -> tuple[int, int] | None:
        """``_select_finished_checkpoint``."""
        cache_len = h.last_seqlen or 0
        if cache_len <= length:
            return cache_len, h.last_idx
        if h.prev_seqlen is None or h.prev_seqlen > length:
            return None
        return h.prev_seqlen, 1 - h.last_idx

    # ---------------------------------------------------------------- lower tiers (hierarchy.py)

    def lease(self, node: Node, pages: int = 0, slot: bool = False) -> Lease | None:
        """Lock ``node``, and take ``pages`` pages and an optional slot (evicting as admissions do)
        for a checkpoint below it; ``None`` if they are not there, and nothing is held."""
        need_slot = slot and self.slot_kind is not None
        self.tree.lock(node)
        got = self._take(self.kv_kind, pages)
        if need_slot and got is not None:
            assert self.slot_kind is not None
            state = self._take(self.slot_kind, 1)
        else:
            state = []
        if got is None or state is None:
            self.free[self.kv_kind].extend(got or [])
            self.tree.unlock(node)
            return None
        lease = Lease(node, got, state[0] if need_slot else None)
        self.leases.append(lease)
        return lease

    def end_lease(self, lease: Lease) -> None:
        """What ``lease`` took goes back, and its node is unlocked."""
        self.free[self.kv_kind].extend(lease.pages)
        if lease.slot is not None and self.slot_kind is not None:
            self.free[self.slot_kind].extend([lease.slot])
        self._drop_lease(lease)

    def graft(self, lease: Lease, tokens: Sequence[int]) -> bool:
        """A restore filled the lease's pages (``tokens`` past its node) and optional slot: the
        checkpoint enters the tree under the node, as a request's would. What the tree already had
        goes back."""
        if self.stale or (self.slot_kind is not None and lease.slot is None):
            self.end_lease(lease)
            return False
        node = lease.node
        first = node.depth // self.page
        assert len(tokens) % self.page == 0 and len(tokens) // self.page == first + len(lease.pages)
        got = self.tree.insert(tokens, [*self.tree.pages_to(node), *lease.pages], lease.slot, anchor=node)
        self._flush_capped()
        self.free[self.kv_kind].extend(lease.pages[i - first] for i in got.dups)
        if self.slot_kind is not None and got.state_existed and lease.slot is not None:
            self.free[self.slot_kind].extend([lease.slot])
        self._drop_lease(lease)
        return not got.state_existed

    def _drop_lease(self, lease: Lease) -> None:
        self.leases.remove(lease)
        self.tree.unlock(lease.node)
        self._flush_if_idle()

    def poll(self) -> bool:
        return False

    def defer(self, request: int, prompt: Sequence[int]) -> bool:
        return False

    @property
    def pending(self) -> bool:
        return False

    # ---------------------------------------------------------------- checks

    def check(self) -> list[str]:
        tree_pages, tree_states = self.tree.held()
        held: dict[str, list[int]] = {
            self.kv_kind: [*tree_pages, *(p for h in self.holdings.values() for p in h.own),
                           *(p for lease in self.leases for p in lease.pages)],
        }
        kinds = [self.kv_kind]
        if self.slot_kind is not None:
            held[self.slot_kind] = [
                *tree_states,
                *(s for h in self.holdings.values() if h.run is not None for s in (h.run, *h.track)),
                *(lease.slot for lease in self.leases if lease.slot is not None),
            ]
            kinds.append(self.slot_kind)
        errors = []
        for kind in kinds:
            ids = sorted([*self.free[kind].returned, *held[kind]])
            if ids != list(range(self.free[kind].fresh, self.capacity[kind])):
                errors.append(f"{kind}: free, held and cached items disagree")
        return errors
