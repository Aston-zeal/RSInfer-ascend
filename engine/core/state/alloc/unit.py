"""``ledger@1``: joint admission over every state kind, from #22, or, with ``alloc.radix_cache``
(the default, as SGLang's), the prefix cache of ``radix.py`` (doc/specs/prefix-cache.md), and with
``hicache.capacity_bytes`` the workers' host memory and a shared store under it (``hierarchy.py``,
doc/specs/2026-11-27-hicache.md).

Each kind's ``Pool`` keeps its own ids; a request is admitted only when every kind has what it
needs, and what one kind gave is given back at once when another refuses (§5.3). No tensors and
no model execution: items are ids the worker's storage units map to memory.

``ledger.domains@1`` is one such ledger per scheduling domain (``sched.domains``), ``ledger@1`` the
first of them: each domain's ranks have stores of their own, so its items and its prefix cache are
its own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import msgspec

from core.common.ids import ProcId
from core.contracts.cache import COMMANDS, replies
from core.contracts.ledger import Admitted, Ledger, LedgerTierFactory, Reserved
from core.contracts.state import StateDecl
from unit.runtime.proxy import ServiceProxy, provision_of

from .cache_client import CacheClient
from .hierarchy import HierarchicalLedger
from .pool import Pool
from .radix import RadixLedger


class JointLedger:
    caches = False

    def __init__(self, declarations: Sequence[StateDecl]) -> None:
        grouped: dict[str, list[StateDecl]] = {}
        for declaration in declarations:
            grouped.setdefault(declaration.kind, []).append(declaration)
        if not grouped:
            raise ValueError("the ledger needs at least one state declaration (alloc.states)")
        self.pools = {kind: Pool(decls) for kind, decls in grouped.items()}
        self.ready = False
        self._empty_reserved = Reserved({}, {}, {})

    def prefill_end(self, start: int, end: int, prompt_len: int) -> int:
        return end

    @property
    def align(self) -> int:
        return 1

    @property
    def max_requests(self) -> int | None:
        return None

    def set_capacity(self, items: Mapping[str, int]) -> None:
        if set(items) != set(self.pools):
            raise ValueError(f"capacities for {sorted(items)}, but the declared kinds are {sorted(self.pools)}")
        for kind, count in items.items():
            self.pools[kind].set_capacity(count)
        self.ready = True

    def fits(self, tokens: int) -> bool:
        return self.ready and all(pool.count(tokens) <= pool.capacity for pool in self.pools.values())

    def match(self, request: int, prompt: Sequence[int]) -> int:
        return 0

    def admit(self, request: int, prompt: Sequence[int], tokens: int, step: int) -> Admitted | None:
        given: dict[str, list[int]] = {}
        for kind, pool in self.pools.items():
            admitted = pool.admit(request, [], 0, tokens, step)
            if admitted is None:
                self.cancel(request, step)
                return None
            given[kind] = admitted.items
        return Admitted(0, given)

    def reserve(self, request: int, upto: int, step: int, speculative: bool = False) -> Reserved | None:
        """Without a cache, speculation changes nothing here: the pages up to ``upto`` are what a
        speculative step may write, and a position counts pages only."""
        given: dict[str, list[int]] | None = None
        for kind, pool in self.pools.items():
            holding = pool.holdings[request]
            n_need = pool.need(request, upto - holding.position)
            if n_need == 0:
                pool.snapshot(request, upto, step)
                continue
            items = pool.take(request, n_need)
            if items is None:
                self.cancel(request, step)
                return None
            pool.snapshot(request, upto, step)
            if given is None:
                given = {}
            given[kind] = items
        return self._empty_reserved if given is None else Reserved(given, {}, {})

    def items(self, request: int) -> dict[str, list[int]]:
        return {kind: list(pool.holdings[request].items) for kind, pool in self.pools.items()}

    def cancel(self, request: int, step: int) -> None:
        for pool in self.pools.values():
            pool.cancel(request, step)

    def commit(self, request: int, prompt: Sequence[int]) -> None:
        pass

    def restart(self, request: int) -> bool:
        return False  # no request starts from a cache here

    def flush(self) -> None:
        pass

    def release(self, request: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        for pool in self.pools.values():
            pool.release(request, last_step)

    def retire(self, step: int, ran: bool = True, advanced: Mapping[int, int] | None = None) -> None:
        for pool in self.pools.values():
            pool.retire(step, ran)

    def check(self) -> list[str]:
        return [error for pool in self.pools.values() for error in pool.check()]

    def poll(self) -> bool:
        return False

    def defer(self, request: int, prompt: Sequence[int]) -> bool:
        return False

    @property
    def pending(self) -> bool:
        return False


def check_page_size(declarations: Sequence[StateDecl], page_size: int) -> None:
    """The ledger counts paged items of the size the worker's store has (``state.kv.page_size``); a
    different size would make it give rows fewer pages than they fill."""
    for d in declarations:
        if d.lifetime == "request" and d.tokens_per_item != page_size:
            raise ValueError(f"alloc.states has {d.kind} pages of {d.tokens_per_item} tokens, the workers' "
                             f"state.kv.page_size is {page_size}")


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        declarations = msgspec.convert(config["alloc.states"], list[StateDecl])
        check_page_size(declarations, config["state.kv.page_size"])
        has_slots = any(d.lifetime == "slot" for d in declarations)
        if config["alloc.radix_cache"] and has_slots and config["spec.algorithm"] and \
                config["alloc.mamba_track_interval"] < config["spec.num_draft_tokens"]:
            # A verify step crosses one tracking boundary at most.
            raise ValueError(f"alloc.mamba_track_interval = {config['alloc.mamba_track_interval']} must be at least "
                             f"spec.num_draft_tokens = {config['spec.num_draft_tokens']}")
        domains = config["sched.domains"]
        if domains < 1:
            raise ValueError(f"sched.domains = {domains} must be at least 1")
        tier_factory = ctx.get("ledger.tier@1")
        if tier_factory is not None:
            target = provision_of(tier_factory).target() if isinstance(tier_factory, ServiceProxy) else tier_factory
            if not isinstance(target, LedgerTierFactory):
                raise TypeError(f"ledger.tier@1 provider {type(target).__name__} must implement LedgerTierFactory")
        tiers = config["hicache.capacity_bytes"] > 0 and (tier_factory is None or not tier_factory.enabled)
        if tiers and not config["alloc.radix_cache"]:
            raise ValueError("hicache.capacity_bytes puts host memory under the GPU prefix cache: it needs "
                             "alloc.radix_cache = true")
        if config["hicache.backup_interval_tokens"] < 0:
            raise ValueError(f"hicache.backup_interval_tokens = {config['hicache.backup_interval_tokens']} must be "
                             "0 (every checkpoint) or positive")
        workers = msgspec.convert(config["sched.workers"], list[ProcId]) if tiers else []
        if tiers and (not workers or len(workers) % domains):
            raise ValueError(f"sched.domains = {domains} does not divide the {len(workers)} worker(s) of sched.workers")

        def ledger(domain: int) -> Ledger:
            if not config["alloc.radix_cache"]:
                base: Ledger = JointLedger(declarations)
                if tier_factory is not None and tier_factory.enabled:
                    return tier_factory.wrap(domain, base, declarations, domains=domains)
                return base
            radix = RadixLedger(declarations, track_interval=config["alloc.mamba_track_interval"],
                                max_states_per_path=config["alloc.mamba_max_states_per_path"],
                                replay_tokens=config["alloc.prefix_replay_tokens"])
            if tier_factory is not None and tier_factory.enabled:
                return tier_factory.wrap(domain, radix, declarations, domains=domains)
            if not tiers:
                return radix
            channels = ctx.get("proc.streams@1")
            if channels is None:
                raise RuntimeError("the hierarchical cache talks to the workers over proc.streams@1, which this "
                                   "process lacks")
            per = len(workers) // domains
            ranks = list(range(domain * per, (domain + 1) * per))
            client = CacheClient(ranks, [channels.writer(workers[r], COMMANDS) for r in ranks],
                                 [channels.reader(replies(r), workers[r].host) for r in ranks],
                                 timeout_s=config["hicache.rpc_timeout_s"])
            return HierarchicalLedger(radix, client, namespace=config["hicache.namespace"],
                                      min_restore_tokens=config["hicache.min_restore_tokens"],
                                      restore_timeout_s=config["hicache.restore_timeout_s"],
                                      probe_timeout_s=config["hicache.probe_timeout_s"],
                                      remote=bool(config["hicache.storage"]),
                                      probe_max_keys=config["hicache.probe_max_keys"],
                                      backup_interval_tokens=config["hicache.backup_interval_tokens"])

        # One ledger per scheduling domain: a domain's ranks hold its requests' items, and what one
        # domain's prefix cache keeps is on its own ranks only.
        ledgers = [ledger(d) for d in range(domains)]
        ctx.provide("ledger@1", ledgers[0])
        ctx.provide("ledger.domains@1", ledgers)
