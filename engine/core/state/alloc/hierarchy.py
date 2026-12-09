"""The prefix cache with tiers below the GPU (doc/specs/2026-11-27-hicache.md): ``HierarchicalLedger``,
the GPU cache (``RadixLedger``, L1) with the workers' host memory (L2) and, optionally, a shared store
(L3, Mooncake Store) underneath, as SGLang's HiCache puts host memory and storage under its radix
cache (``HiRadixCache``).

Everything the ledger does is the GPU cache's (``ledger@1`` as before); this adds two things, never
waiting for either:

- **Backup** (write-through): a checkpoint that enters the GPU cache from a request (``on_insert``) is
  copied to every rank's host memory, unless their views already have it (or a view is not in step:
  right after a change, until every rank told what it holds). Its node stays locked, so its pages and
  slot state stay put, until every rank answered. Pages are shared between checkpoints, but each
  checkpoint has a slot state of its own (a GDN state is 100 MiB and more on a large model), so with
  ``backup_interval_tokens`` not every checkpoint is: one at least that many tokens past the request's
  last backup, the branching point (where the request left what the cache held: a shared prefix), and
  the request's last checkpoint once it ended.
- **Restore**: a waiting request whose prompt has a longer checkpoint in host memory than the GPU
  cache holds waits (``defer``; the others are scheduled meanwhile) while its pages beyond the GPU
  prefix and the slot state are written into items taken for it (``RadixLedger.lease``); once every
  rank did, the checkpoint enters the GPU cache (``graft``) and the request is admitted as any other
  that starts from the cache. Without one in host memory, the shared store is asked (``probe_remote``)
  for the checkpoints on the grid, and the longest it has is read through host memory
  (``fetch_restore``). A restore that fails gives its items back and the request computes its prompt;
  one that takes longer than ``restore_timeout_s`` no longer holds the request, which then computes,
  but keeps its items until every rank answered.

Pages are named by chained hashes in ``hicache.namespace`` (``core.contracts.cache``), a checkpoint by
its last page's.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.contracts.cache import block_chain_hashes, checkpoint_key
from core.contracts.ledger import Admitted, Reserved

from .cache_client import CacheClient
from .radix import Lease, Node, RadixLedger

STATS_EVERY_S = 60.0


@dataclass
class Restore:
    key: str
    lease: Lease
    tokens: Sequence[int]
    """The checkpoint's tokens, from position 0."""


@dataclass
class Probe:
    request: int
    prompt: Sequence[int]
    pages: list[int]
    """Candidate checkpoints, as page counts, longest first."""


@dataclass
class Wait:
    call: int
    since: float
    timeout_s: float


class HierarchicalLedger:
    caches = True

    def __init__(self, radix: RadixLedger, client: CacheClient, *, namespace: str, min_restore_tokens: int = 64,
                 restore_timeout_s: float = 5.0, probe_timeout_s: float = 1.0, remote: bool = False,
                 probe_max_keys: int = 4096, backup_interval_tokens: int = 0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.radix, self.client, self.namespace = radix, client, namespace
        self.min_restore_tokens, self.remote, self.probe_max_keys = max(1, min_restore_tokens), remote, probe_max_keys
        self.restore_timeout_s, self.probe_timeout_s, self.clock = restore_timeout_s, probe_timeout_s, clock
        self.backup_interval = max(0, backup_interval_tokens)
        """0: every checkpoint is backed up."""
        self.chains: dict[int, list[bytes]] = {}
        """Request -> the hashes of its pages computed so far (prompt, then output)."""
        self.backed: dict[int, int] = {}
        """Running request -> how far its checkpoints are backed up (or were in host memory already)."""
        self.tail: dict[int, tuple[Node, Sequence[int]]] = {}
        """Running request -> its latest checkpoint not backed up, and the tokens up to it: backed up once
        the request ended. It is the request's anchor, locked until then."""
        self.backups: dict[int, Lease] = {}
        self.restores: dict[int, Restore] = {}
        self.restoring: dict[str, int] = {}
        """Checkpoint -> the call bringing it up: requests that want it wait for that one."""
        self.probes: dict[int, Probe] = {}
        self.waits: dict[int, Wait] = {}
        self.checked: dict[int, tuple[int, int]] = {}
        """Waiting request -> (views' version, tree's insert version) when it was last looked up."""
        self.probed: set[int] = set()
        self.done: set[int] = set()
        """Waiting requests that waited once and are not held again."""
        self.stats = {"backups": 0, "restored": 0, "fetched": 0, "failed": 0, "gave_up": 0}
        self.reported: dict[str, int] = dict(self.stats)
        self.reported_at = -STATS_EVERY_S
        radix.on_insert = self._inserted
        client.resync()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.radix, name)  # the GPU cache's own state, for whoever looks into it

    # ---------------------------------------------------------------- ledger@1: the GPU cache's

    @property
    def ready(self) -> bool:
        return self.radix.ready

    @property
    def align(self) -> int:
        return self.radix.align

    @property
    def max_requests(self) -> int | None:
        return self.radix.max_requests

    def prefill_end(self, start: int, end: int, prompt_len: int) -> int:
        return self.radix.prefill_end(start, end, prompt_len)

    def set_capacity(self, items: Mapping[str, int]) -> None:
        self.radix.set_capacity(items)

    def flush(self) -> None:
        self.radix.flush()
        self.client.resync()  # a change may have reloaded the host caches too

    def fits(self, tokens: int) -> bool:
        return self.radix.fits(tokens)

    def match(self, request: int, prompt: Sequence[int]) -> int:
        return self.radix.match(request, prompt)

    def admit(self, request: int, prompt: Sequence[int], tokens: int, step: int) -> Admitted | None:
        got = self.radix.admit(request, prompt, tokens, step)
        if got is not None:
            self._forget_waiting(request)
        return got

    def reserve(self, request: int, upto: int, step: int, speculative: bool = False) -> Reserved | None:
        return self.radix.reserve(request, upto, step, speculative)

    def items(self, request: int) -> dict[str, list[int]]:
        return self.radix.items(request)

    def cancel(self, request: int, step: int) -> None:
        self.radix.cancel(request, step)

    def commit(self, request: int, prompt: Sequence[int]) -> None:
        self.radix.commit(request, prompt)

    def restart(self, request: int) -> bool:
        return self.radix.restart(request)

    def release(self, request: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        self._forget_waiting(request)
        self.radix.release(request, last_step, tokens)
        self._ended()
        self._forget_chains()

    def retire(self, step: int, ran: bool = True, advanced: Mapping[int, int] | None = None) -> None:
        self.radix.retire(step, ran, advanced)  # a release that waited for this step ends here
        self._ended()
        self._forget_chains()

    def check(self) -> list[str]:
        return self.radix.check()

    # ---------------------------------------------------------------- the tiers below

    @property
    def pending(self) -> bool:
        return bool(self.backups or self.restores or self.probes)

    def poll(self) -> bool:
        version = self.client.version
        done = self.client.poll()
        self._report()
        for call in done:
            if call.request_id in self.backups:
                self.radix.end_lease(self.backups.pop(call.request_id))
                self.stats["backups"] += call.ok
            elif call.request_id in self.restores:
                self._restored(call.request_id, call.ok)
            elif call.request_id in self.probes:
                self._probed(call.request_id, [all(a is not None and i < len(a.available) and a.available[i]
                                                   for a in call.answers.values())
                                               for i in range(len(self.probes[call.request_id].pages))])
        return bool(done) or version != self.client.version

    def defer(self, request: int, prompt: Sequence[int]) -> bool:
        wait = self.waits.get(request)
        if wait is not None:
            if self.clock() - wait.since < wait.timeout_s:
                return True
            del self.waits[request]  # what was asked goes on; the request no longer waits for it
            self.done.add(request)
            self.stats["gave_up"] += 1
            return False
        radix = self.radix
        if request in self.done or not radix.ready or radix.stale:
            return False
        seen = (self.client.version, radix.tree.insert_version)
        if self.checked.get(request) == seen:
            return False
        self.checked[request] = seen
        match = radix._resolve_match(request, prompt)
        anchor = match.node
        matched = match.kv if radix.slot_kind is None else anchor.depth
        limit = len(radix._limit(prompt)) // radix.page
        chain = self._chain(request, prompt, limit)
        shortest = matched + self.min_restore_tokens
        for pages in range(limit, 0, -1):
            if pages * radix.page < shortest:
                break
            if self.client.has(checkpoint_key(chain[pages - 1])):
                return self._restore(request, prompt, anchor, pages, "restore")
        if not self.remote or request in self.probed:
            return False
        grid = radix.grid // radix.page
        candidates = [p for p in range(limit, 0, -1) if p * radix.page >= shortest and p % grid == 0]
        if not candidates:
            return False
        candidates = candidates[:self.probe_max_keys]
        self.probed.add(request)
        call = self.client.call("probe_remote", keys=[checkpoint_key(chain[p - 1]) for p in candidates])
        self.probes[call] = Probe(request, prompt, candidates)
        self.waits[request] = Wait(call, self.clock(), self.probe_timeout_s)
        return True

    def _restore(self, request: int, prompt: Sequence[int], anchor: Node, pages: int, operation: str) -> bool:
        radix = self.radix
        chain = self.chains[request][:pages]
        key = checkpoint_key(chain[-1])
        if key in self.restoring:  # another request is bringing it up already
            self.waits[request] = Wait(self.restoring[key], self.clock(), self.restore_timeout_s)
            return True
        first = anchor.depth // radix.page
        lease = radix.lease(anchor, pages - first, slot=radix.slot_kind is not None)
        if lease is None:  # no room for it now: asked again next time, as an admission would be
            self.checked.pop(request, None)
            return False
        restore_items: dict[str, list[int]] = {radix.kv_kind: lease.pages}
        if radix.slot_kind is not None:
            assert lease.slot is not None
            restore_items[radix.slot_kind] = [lease.slot]
        call = self.client.call("restore" if operation == "restore" else "fetch_restore", key=key,
                                items=restore_items, block_hashes=chain, kv_offset=first)
        self.restores[call] = Restore(key, lease, prompt[:pages * radix.page])
        self.restoring[key] = call
        self.waits[request] = Wait(call, self.clock(), self.restore_timeout_s)
        return True

    def _restored(self, call: int, ok: bool) -> None:
        r = self.restores.pop(call)
        del self.restoring[r.key]
        if ok and self.radix.graft(r.lease, r.tokens):
            self.stats["restored"] += 1
        elif not ok:
            self.radix.end_lease(r.lease)
            self.stats["failed"] += 1
        for request in [q for q, w in self.waits.items() if w.call == call]:
            del self.waits[request]
            if not ok:
                self.done.add(request)  # it computes its prompt instead

    def _probed(self, call: int, found: list[bool]) -> None:
        probe = self.probes.pop(call)
        wait = self.waits.get(probe.request)
        if wait is None or wait.call != call:
            return  # it stopped waiting meanwhile
        del self.waits[probe.request]
        pages = next((p for p, f in zip(probe.pages, found, strict=True) if f), None)
        radix = self.radix
        if pages is None or radix.stale:
            return
        match = radix._resolve_match(probe.request, probe.prompt)
        anchor = match.node
        matched = match.kv if radix.slot_kind is None else anchor.depth
        if pages * radix.page < matched + self.min_restore_tokens:
            return
        if self._restore(probe.request, probe.prompt, anchor, pages, "fetch_restore"):
            self.stats["fetched"] += 1

    def _inserted(self, request: int, node: Node, tokens: Sequence[int]) -> None:
        if not self.client.synced or (self.radix.slot_kind is not None and node.state is None):
            return  # a host cache not heard from may never answer: its node would stay locked
        h = self.radix.holdings.get(request)
        branching = h is not None and h.branching == len(tokens)
        if self.backup_interval and not branching and len(tokens) - self.backed.get(request, 0) < self.backup_interval:
            self.tail[request] = (node, tokens)
            return
        self._backup(request, node, tokens)

    def _ended(self) -> None:
        """Requests that ended: their last checkpoint, if not backed up yet, is now (the radix ledger has just
        unlocked it, and nothing took its items since)."""
        radix = self.radix
        for request in [r for r in self.tail if r not in radix.holdings]:
            node, tokens = self.tail.pop(request)
            if (self.client.synced and node.alive and (radix.slot_kind is None or node.state is not None)
                    and radix.tree.match(tokens).node is node):
                self._backup(request, node, tokens)
        for request in [r for r in self.backed if r not in radix.holdings]:
            del self.backed[request]

    def _backup(self, request: int, node: Node, tokens: Sequence[int]) -> None:
        radix = self.radix
        self.tail.pop(request, None)
        self.backed[request] = max(self.backed.get(request, 0), len(tokens))
        pages = len(tokens) // radix.page
        chain = self._chain(request, tokens, pages)
        key = checkpoint_key(chain[-1])
        if self.client.has(key):
            return
        lease = radix.lease(node)
        assert lease is not None
        backup_items: dict[str, list[int]] = {radix.kv_kind: radix.tree.pages_to(node)}
        if radix.slot_kind is not None:
            assert node.state is not None
            backup_items[radix.slot_kind] = [node.state]
        call = self.client.call("backup", key=key, items=backup_items, block_hashes=chain)
        self.backups[call] = lease

    # ---------------------------------------------------------------- bookkeeping

    def _report(self) -> None:
        """A line of counts at most every ``STATS_EVERY_S``, when they changed."""
        now = self.clock()
        if now < self.reported_at + STATS_EVERY_S or self.stats == self.reported:
            return
        self.reported_at, self.reported = now, dict(self.stats)
        print("core.state.alloc: hicache: " + ", ".join(f"{k} {v}" for k, v in self.stats.items()), file=sys.stderr,
              flush=True)

    def _chain(self, request: int, tokens: Sequence[int], pages: int) -> list[bytes]:
        """The hashes of the first ``pages`` pages of ``tokens``: the request's tokens so far (its prompt,
        then its output), so what was hashed once is not hashed again."""
        chain = self.chains.setdefault(request, [])
        page = self.radix.page
        if len(chain) < pages:
            chain.extend(block_chain_hashes(self.namespace, tokens[len(chain) * page:pages * page], page,
                                            parent=chain[-1] if chain else None))
        return chain[:pages]

    def _forget_waiting(self, request: int) -> None:
        self.waits.pop(request, None)
        self.checked.pop(request, None)
        self.probed.discard(request)
        self.done.discard(request)

    def _forget_chains(self) -> None:
        waiting = set(self.waits) | {p.request for p in self.probes.values()}
        for request in [r for r in self.chains if r not in self.radix.holdings and r not in self.radix.matches
                        and r not in waiting]:
            del self.chains[request]
