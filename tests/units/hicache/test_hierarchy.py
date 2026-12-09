"""The scheduler host's side of the hierarchical cache (``core.state.alloc.hierarchy``), on ids alone:
the GPU cache's checkpoints backed up to the workers (scripted here), held in place until every rank
answered; a waiting request held while its prefix comes back, admitted from it afterwards, or, when it
does not come, computing its prompt as without the tiers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import msgspec

from core.contracts.cache import Change, Command, Reply, block_chain_hashes, checkpoint_key
from core.contracts.state import StateDecl
from core.sched.drain import Drain
from core.state.alloc.cache_client import CacheClient
from core.state.alloc.hierarchy import HierarchicalLedger
from core.state.alloc.radix import RadixLedger
from tests.units.hicache.support import Pipe

KV, GDN = "kv.paged", "gdn.slots"
PAGE = 16
DECLS = [StateDecl(KV, 0, {"k": ((PAGE, 1, 8), "bf16")}, "request", tokens_per_item=PAGE),
         StateDecl(GDN, 1, {"s": ((8, 8), "f32")}, "slot")]
PROMPT = list(range(1000, 1200))  # 200 tokens: the checkpoint grid (64) puts a state at 192


@dataclass
class Workers:
    """The ranks' ends of the streams, and what each rank's host cache holds."""

    ranks: int = 1
    commands: list[Pipe] = field(default_factory=list[Pipe])
    replies: list[Pipe] = field(default_factory=list[Pipe])
    held: list[set[str]] = field(default_factory=list[set[str]])
    sequence: int = 1

    def __post_init__(self) -> None:
        self.commands = [Pipe() for _ in range(self.ranks)]
        self.replies = [Pipe() for _ in range(self.ranks)]
        self.held = [set() for _ in range(self.ranks)]

    def pending(self, rank: int = 0) -> list[Command]:
        return [msgspec.msgpack.decode(raw, type=Command) for raw in list(self.commands[rank].queue)]

    def answer(self, ok: Callable[[Command], bool] = lambda c: True, rank: int | None = None) -> list[Command]:
        """Every rank (or ``rank``) answers what it was sent."""
        done: list[Command] = []
        for r in range(self.ranks) if rank is None else [rank]:
            while (raw := self.commands[r].read()) is not None:
                c = msgspec.msgpack.decode(raw, type=Command)
                good = ok(c)
                changes: list[Change] = []
                if c.operation == "backup" and good:
                    self.held[r].add(c.key)
                    changes = [Change(self.sequence, True, c.key)]
                    self.sequence += 1
                snapshot = c.after_sequence == 0
                if snapshot:
                    changes = [Change(0, True, k) for k in self.held[r]]
                self.replies[r].write(msgspec.msgpack.encode(Reply("w", good, c.request_id, changes, snapshot, 1,
                                                                   self.sequence)))
                done.append(c)
        return done


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(workers: Workers, clock: Clock | None = None, restore_timeout_s: float = 5.0,
         backup_interval_tokens: int = 0) -> HierarchicalLedger:
    radix = RadixLedger(DECLS)
    radix.set_capacity({KV: 64, GDN: 20})
    client = CacheClient(list(range(workers.ranks)), workers.commands, workers.replies, timeout_s=1e9)
    led = HierarchicalLedger(radix, client, namespace="ns", min_restore_tokens=16, clock=clock or Clock(),
                             restore_timeout_s=restore_timeout_s, backup_interval_tokens=backup_interval_tokens)
    workers.answer()  # the first status
    led.poll()
    return led


def compute(led: HierarchicalLedger, rid: int, prompt: list[int], step: int) -> None:
    """Admit ``rid``, compute its prompt in one step, retire it and commit what it computed."""
    assert led.admit(rid, prompt, len(prompt) + 10, step) is not None
    assert led.reserve(rid, len(prompt), step) is not None
    led.retire(step)
    led.commit(rid, prompt)


def end(led: HierarchicalLedger, rid: int, prompt: list[int], step: int) -> None:
    led.release(rid, step - 1, prompt)


def key_at(pages: int) -> str:
    return checkpoint_key(block_chain_hashes("ns", PROMPT, PAGE)[pages - 1])


def test_a_new_checkpoint_is_backed_up_and_held_in_place_until_every_rank_answered() -> None:
    workers = Workers(ranks=2)
    led = make(workers)
    compute(led, 1, PROMPT, 1)
    (backup,) = workers.pending(0)
    assert backup.operation == "backup" and backup.key == key_at(12) and len(backup.items[KV]) == 12
    assert led.radix.leases and led.pending and led.check() == []
    workers.answer(rank=0)
    led.poll()
    assert led.radix.leases and not led.client.has(key_at(12))  # rank 1 has not answered
    workers.answer(rank=1)
    led.poll()
    assert not led.radix.leases and not led.pending and led.client.has(key_at(12))
    end(led, 1, PROMPT, 2)
    assert led.check() == []


def backups(workers: Workers) -> list[str]:
    return [c.key for c in workers.pending() if c.operation == "backup"]


def test_with_an_interval_a_request_s_last_checkpoint_is_backed_up_once_it_ended() -> None:
    workers = Workers()
    led = make(workers, backup_interval_tokens=1000)
    compute(led, 1, PROMPT, 1)
    assert backups(workers) == [] and not led.radix.leases  # 192 tokens: short of the interval
    end(led, 1, PROMPT, 2)
    assert backups(workers) == [key_at(12)] and led.radix.leases
    workers.answer()
    led.poll()
    assert led.client.has(key_at(12)) and not led.radix.leases and not led.tail and not led.backed
    assert led.check() == []


def test_a_checkpoint_far_enough_past_the_last_backup_is_backed_up_at_once() -> None:
    workers = Workers()
    led = make(workers, backup_interval_tokens=128)
    compute(led, 1, PROMPT, 1)
    assert backups(workers) == [key_at(12)]
    end(led, 1, PROMPT, 2)
    assert backups(workers) == [key_at(12)]  # nothing newer to back up when it ends


def test_with_a_step_in_flight_the_last_checkpoint_is_backed_up_once_it_retired() -> None:
    workers = Workers()
    led = make(workers, backup_interval_tokens=1000)
    compute(led, 1, PROMPT, 1)
    assert led.reserve(1, len(PROMPT) + 1, 2) is not None  # a decode step in flight (overlap)
    led.release(1, 2, PROMPT)
    assert backups(workers) == [] and 1 in led.radix.holdings
    led.retire(2)
    assert backups(workers) == [key_at(12)] and 1 not in led.radix.holdings


def test_the_branching_point_is_backed_up_at_once() -> None:
    """A request that leaves what the cache holds keeps its state where it left it: that is the prefix
    the two share, worth keeping below the GPU even short of the interval."""
    workers = Workers()
    led = make(workers, backup_interval_tokens=1000)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    other = [*PROMPT[:150], *range(5000, 5060)]
    compute(led, 2, other, 3)
    assert led.radix.holdings[2].branching == 128
    assert backups(workers) == [key_at(8)]
    workers.answer()
    led.poll()
    end(led, 2, other, 4)
    assert backups(workers) == []  # its last checkpoint is that one
    assert led.check() == []


def test_a_status_lost_on_the_way_is_sent_again() -> None:
    """Until every rank answered a status, the views are not in step and nothing is backed up: a lost one
    must not leave them so for good."""
    workers = Workers()
    clock = Clock()
    client = CacheClient([0], workers.commands, workers.replies, timeout_s=5.0, clock=clock)
    client.resync()
    raw = workers.commands[0].read()
    assert raw is not None
    lost = msgspec.msgpack.decode(raw, type=Command)
    assert lost.operation == "status"
    client.poll()
    assert not workers.pending() and not client.synced
    clock.now = 6.0
    client.poll()
    (again,) = workers.pending()
    assert again.operation == "status" and again.request_id == lost.request_id
    workers.answer()
    client.poll()
    assert client.synced


def test_a_restore_with_no_room_for_now_is_tried_again_once_there_is() -> None:
    """Nothing entered the tree and no view changed in between: what freed the items is another request
    ending. It is tried again all the same, as an admission would be."""
    workers = Workers()
    led = make(workers)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    led.flush()
    workers.answer()
    led.poll()
    blocker = list(range(5000, 5000 + 60 * PAGE))
    assert led.admit(9, blocker, len(blocker), 3) is not None  # 60 of the 64 pages
    assert not led.defer(2, PROMPT) and not workers.pending()  # 12 pages do not fit now
    led.release(9, 3, ())
    led.retire(3)
    assert led.defer(2, PROMPT)
    assert [c.operation for c in workers.pending()] == ["restore"]


def test_a_waiting_request_waits_for_its_prefix_from_host_memory_and_then_starts_from_it() -> None:
    workers = Workers()
    led = make(workers)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    led.flush()  # the GPU cache is gone
    workers.answer()
    led.poll()
    assert led.match(2, PROMPT) == 0
    assert led.defer(2, PROMPT)
    (restore,) = workers.pending()
    assert restore.operation == "restore" and restore.key == key_at(12) and restore.kv_offset == 0
    assert len(restore.items[KV]) == 12 and len(restore.items[GDN]) == 1 and led.check() == []
    assert led.defer(2, PROMPT)  # still on its way
    workers.answer()
    led.poll()
    assert not led.defer(2, PROMPT) and led.match(2, PROMPT) == 192
    got = led.admit(2, PROMPT, 210, 3)
    assert got is not None and got.prefix == 192 and led.check() == []


def test_requests_that_want_the_same_checkpoint_wait_for_one_restore() -> None:
    workers = Workers()
    led = make(workers)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    led.flush()
    workers.answer()
    led.poll()
    assert led.defer(2, PROMPT) and led.defer(3, [*PROMPT, 5, 6, 7])
    assert [c.operation for c in workers.pending()] == ["restore"]
    workers.answer()
    led.poll()
    assert not led.defer(2, PROMPT) and not led.defer(3, [*PROMPT, 5, 6, 7])
    assert led.match(3, [*PROMPT, 5, 6, 7]) == 192


def test_a_restore_that_fails_gives_its_items_back_and_the_request_computes_its_prompt() -> None:
    workers = Workers()
    led = make(workers)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    led.flush()
    workers.answer()
    led.poll()
    assert led.defer(2, PROMPT)
    workers.answer(ok=lambda c: c.operation != "restore")  # evicted on the worker meanwhile
    led.poll()
    assert not led.radix.leases and led.check() == [] and led.stats["failed"] == 1
    assert not led.defer(2, PROMPT) and led.match(2, PROMPT) == 0
    got = led.admit(2, PROMPT, 210, 3)
    assert got is not None and got.prefix == 0


def test_a_slow_restore_stops_holding_the_request_but_keeps_its_items_until_answered() -> None:
    workers = Workers()
    clock = Clock()
    led = make(workers, clock, restore_timeout_s=5.0)
    compute(led, 1, PROMPT, 1)
    end(led, 1, PROMPT, 2)
    workers.answer()
    led.poll()
    led.flush()
    workers.answer()
    led.poll()
    assert led.defer(2, PROMPT)
    clock.now = 6.0
    assert not led.defer(2, PROMPT) and led.stats["gave_up"] == 1
    assert led.admit(2, PROMPT, 210, 3) is not None  # it computes its prompt
    assert led.radix.leases and led.pending  # the restore's items are not given back on time alone
    workers.answer()
    led.poll()
    assert not led.radix.leases and led.match(4, PROMPT) == 192  # it still lands, for those after
    assert led.check() == []


def test_a_change_waits_for_the_copies_in_flight() -> None:
    loop = SimpleNamespace(drain_mode=None, held=False, occupancy=lambda: (0, 0, 0), cache_pending=lambda: True,
                           end_all=lambda message: 0)
    drain = Drain(cast(Any, loop))
    drain.start_drain({"mode": "refuse"})
    assert not drain.drained()
    loop.cache_pending = lambda: False
    assert drain.drained()


def test_pure_paged_kv_hierarchical_backup_and_restore() -> None:
    workers = Workers()
    kv_only = [StateDecl("kv.custom", 0, {"k": ((PAGE, 1, 8), "bf16")}, "request", tokens_per_item=PAGE)]
    radix = RadixLedger(kv_only)
    radix.set_capacity({"kv.custom": 64})
    client = CacheClient([0], workers.commands, workers.replies, timeout_s=1e9)
    led = HierarchicalLedger(radix, client, namespace="ns", min_restore_tokens=16, clock=Clock())
    workers.answer()
    led.poll()

    prompt = list(range(1000, 1081))  # 81 tokens -> 5 whole pages (80 tokens) cached, leaving 1 replay token
    # Concurrent requests committing the same pure-KV prefix must emit only one backup RPC.
    assert led.admit(1, prompt, len(prompt) + 10, 1) is not None
    assert led.admit(10, prompt, len(prompt) + 10, 1) is not None
    assert led.reserve(1, len(prompt), 1) is not None
    assert led.reserve(10, len(prompt), 1) is not None
    led.retire(1)
    led.commit(1, prompt)
    led.commit(10, prompt)
    (backup,) = workers.pending(0)
    assert backup.operation == "backup" and set(backup.items) == {"kv.custom"} and len(backup.items["kv.custom"]) == 5
    workers.answer()
    led.poll()
    end(led, 1, prompt, 2)
    end(led, 10, prompt, 2)
    led.flush()
    workers.answer()
    led.poll()
    assert led.match(2, prompt) == 0

    assert led.defer(2, prompt)
    (restore,) = workers.pending(0)
    assert restore.operation == "restore" and set(restore.items) == {"kv.custom"} and len(restore.items["kv.custom"]) == 5
    workers.answer()
    led.poll()
    assert not led.defer(2, prompt) and led.match(2, prompt) == 80
    got = led.admit(2, prompt, 96, 3)
    assert got is not None and got.prefix == 80
    led.release(2, 3, prompt)
    assert led.check() == []
