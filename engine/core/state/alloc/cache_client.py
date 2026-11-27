"""The scheduler host's end of the host cache's control streams, for one scheduling domain
(doc/specs/2026-11-27-hicache.md).

A call goes to every rank of the domain (``Command`` on its reader ``hicache``) and is done once each
rank answered (``Reply`` on this host's reader ``hicache.<rank>``), or was replaced: a rank whose
streams go over a new connection is a new process, its host cache empty, and what was asked of the old
one is answered with nothing. A rank that has not answered within ``timeout_s`` is asked again, with
the same request id; nothing is given up on time alone. Nothing here waits: commands are queued and
written when the reader takes them, answers taken when they are there.

Every answer carries what entered and left that rank's host cache since the sender last heard; from
these each rank's view (``View``) is kept, and a checkpoint is in the domain's host tier when every
rank's view has it.
"""

from __future__ import annotations

import random
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import msgspec

from core.contracts.cache import Command, Operation, Reply


class Reader(Protocol):
    def read(self, timeout: float | None = None) -> bytes | None: ...
    @property
    def generation(self) -> int: ...


class Writer(Protocol):
    generation: int

    def write(self, data: bytes, timeout: float | None = None) -> bool: ...


@dataclass
class View:
    """What one rank's host cache holds, as far as its answers told."""

    identity: str = ""
    keys: set[str] = field(default_factory=set[str])
    after: int = 0
    """The sequence of the next change to hear of; 0: none heard yet (the next answer is a snapshot)."""

    @property
    def synced(self) -> bool:
        return self.after > 0


@dataclass
class Call:
    request_id: int
    operation: Operation
    fields: dict[str, Any]
    answers: dict[int, Reply | None] = field(default_factory=dict[int, Reply | None])
    """Rank -> its answer; ``None``: the rank was replaced before it answered."""
    sent: dict[int, float] = field(default_factory=dict[int, float])

    @property
    def ok(self) -> bool:
        return all(a is not None and a.ok for a in self.answers.values())


class CacheClient:
    def __init__(self, ranks: Sequence[int], writers: Sequence[Writer], readers: Sequence[Reader], *,
                 timeout_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        if not ranks or len(ranks) != len(writers) or len(ranks) != len(readers):
            raise ValueError("one writer and one reader per rank of the domain")
        self.ranks = list(ranks)
        self.writers = dict(zip(ranks, writers, strict=True))
        self.readers = dict(zip(ranks, readers, strict=True))
        self.timeout_s, self.clock = timeout_s, clock
        self.views = {r: View() for r in ranks}
        self.outbox: dict[int, deque[bytes]] = {r: deque() for r in ranks}
        self.calls: dict[int, Call] = {}
        self.generations = {r: (self.writers[r].generation, self.readers[r].generation) for r in ranks}
        self.next_id = random.getrandbits(40) << 16
        """Request ids of this instance: a worker answers each once, also to a scheduler host restarted."""
        self.version = 0
        """Bumped whenever a view changes."""
        self.status: int | None = None
        """The ``status`` call in flight: one at a time."""

    def call(self, operation: Operation, **fields: Any) -> int:
        """Ask every rank; the request id. The command carries each rank's view (``identity``,
        ``after_sequence``) as of when it is written."""
        self.next_id += 1
        call = Call(self.next_id, operation, fields)
        self.calls[call.request_id] = call
        for rank in self.ranks:
            self._send(call, rank)
        self._flush()
        return call.request_id

    def has(self, key: str) -> bool:
        return all(v.synced and key in v.keys for v in self.views.values())

    @property
    def synced(self) -> bool:
        return all(v.synced for v in self.views.values())

    def identity(self, rank: int) -> str:
        return self.views[rank].identity

    def resync(self) -> None:
        """Hear of every rank's host cache afresh."""
        for view in self.views.values():
            view.after = 0
        self._ask_status()

    def _ask_status(self) -> None:
        if self.status is None:
            self.status = self.call("status")

    def poll(self) -> list[Call]:
        """Calls every rank has answered since the last poll."""
        self._check_peers()
        for rank, reader in self.readers.items():
            for _ in range(256):
                raw = reader.read(timeout=0)
                if raw is None:
                    break
                self._take(rank, raw)
        now = self.clock()
        for call in self.calls.values():
            if call.operation == "status":
                continue  # asked again once answered, if a view still needs it
            for rank in self.ranks:
                if rank not in call.answers and now - call.sent.get(rank, now) > self.timeout_s:
                    _note(f"rank {rank} has not answered {call.operation} {call.request_id} in {self.timeout_s} s: "
                          "asking again")
                    self._send(call, rank)
        done = [c for c in self.calls.values() if len(c.answers) == len(self.ranks)]
        for c in done:
            del self.calls[c.request_id]
            if c.request_id == self.status:
                self.status = None
        if not self.synced:
            self._ask_status()  # a view started over: hear all of it
        self._flush()
        return done

    def _send(self, call: Call, rank: int) -> None:
        view = self.views[rank]
        command = Command(view.identity, call.operation, call.request_id, after_sequence=view.after, **call.fields)
        self.outbox[rank].append(msgspec.msgpack.encode(command))
        call.sent[rank] = self.clock()

    def _flush(self) -> None:
        for rank, queue in self.outbox.items():
            writer = self.writers[rank]
            while queue:
                try:
                    if not writer.write(queue[0], timeout=0):
                        break
                except TimeoutError:
                    break
                queue.popleft()

    def _take(self, rank: int, raw: bytes) -> None:
        try:
            reply = msgspec.msgpack.decode(raw, type=Reply)
        except Exception as e:  # noqa: BLE001 - a bad record is dropped
            _note(f"rank {rank}: answer dropped: {type(e).__name__}: {e}")
            return
        call = self.calls.get(reply.request_id)
        if call is None or rank in call.answers:
            return  # an answer to a call of an earlier instance, or one answered already
        call.answers[rank] = reply
        self._hear(rank, reply)

    def _hear(self, rank: int, reply: Reply) -> None:
        view = self.views[rank]
        if reply.identity != view.identity:
            view.identity, view.keys, view.after = reply.identity, set(), 0
            self.version += 1
        if reply.snapshot:
            view.keys = {c.key for c in reply.changes}
            view.after = reply.next_sequence
            self.version += 1
            return
        if not view.synced:
            return  # an incremental answer to a command sent before this view started over
        for c in reply.changes:
            if c.sequence >= view.after:
                if c.added:
                    view.keys.add(c.key)
                else:
                    view.keys.discard(c.key)
                self.version += 1
        view.after = max(view.after, reply.next_sequence)

    def _check_peers(self) -> None:
        for rank in self.ranks:
            now = (self.writers[rank].generation, self.readers[rank].generation)
            before = self.generations[rank]
            if now == before:
                continue
            self.generations[rank] = now
            if not any(b and n != b for b, n in zip(before, now, strict=True)):
                continue  # a first connection, not a new process
            _note(f"rank {rank}'s host cache is a new process: what it was asked is answered with nothing")
            self.views[rank] = View()
            self.version += 1
            for call in self.calls.values():
                call.answers.setdefault(rank, None)
            self.outbox[rank].clear()


def _note(text: str) -> None:
    print(f"core.state.alloc: hicache: {text}", file=sys.stderr, flush=True)
