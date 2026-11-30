"""``core.sched`` and ``Ledger.defer`` (doc/specs/2026-11-27-hicache.md): a waiting request whose prefix a
lower tier of the cache brings up waits for it. The ledger is asked only when the request could be
admitted this turn (a row for it), so requests further back neither lease items nor run down their wait;
a request held by one domain's ledger stays routed to that domain, and once it is admitted, the other
domains' ledgers forget it. The ledgers' ``defer`` is scripted here; the fixture workers check the plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from tests.units.scheduler.support import Bed, bed, request


def script(monkeypatch: pytest.MonkeyPatch, b: Bed, domain: int,
           holds: Callable[[int], bool]) -> tuple[list[tuple[int, int]], list[int]]:
    """``domain``'s ledger answers ``defer`` with ``holds(request)``; what it was asked (request, rows in
    use then) and which requests it was told to release."""
    led = b.engine.ledgers[domain]
    asked: list[tuple[int, int]] = []
    released: list[int] = []
    real_release = led.release

    def defer(rid: int, prompt: Sequence[int]) -> bool:
        asked.append((rid, sum(1 for r in b.engine.table.entries() if r.row is not None)))
        return holds(rid)

    def release(rid: int, last_step: int, tokens: Sequence[int] = ()) -> None:
        released.append(rid)
        real_release(rid, last_step, tokens)
    monkeypatch.setattr(led, "defer", defer)
    monkeypatch.setattr(led, "release", release)
    return asked, released


def test_a_request_is_asked_about_only_when_a_row_is_free_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    reqs = [request(i, [i, i + 1, i + 2], 8) for i in (1, 2, 3)]
    with bed(delay_s=0.002, max_batch=1) as b:
        asked, _ = script(monkeypatch, b, 0, lambda rid: False)
        b.client.send(reqs)
        b.run_until(b.finished(1, 2, 3))
        assert {rid for rid, _ in asked} == {1, 2, 3}
        assert all(used == 0 for _, used in asked), asked  # never while the only row was taken


def test_a_request_held_by_a_domain_stays_there_and_the_other_domains_forget_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    turns = {"left": 3}

    def coming_up(rid: int) -> bool:
        if rid != 1 or turns["left"] == 0:
            return False
        turns["left"] -= 1
        return True
    with bed(delay_s=0.002, max_batch=2, config={"sched.domains": 2}) as b:
        asked0, released0 = script(monkeypatch, b, 0, lambda rid: False)
        asked1, _ = script(monkeypatch, b, 1, coming_up)
        b.client.send([request(9, [9, 8, 7], 40)])  # domain 0 (where both are equal, the first)
        b.run_until(lambda: len(b.client.outputs[9].tokens) >= 1)
        b.client.send([request(1, [1, 2, 3], 5)])  # domain 1: more rows free; its prefix is coming up there
        b.run_until(lambda: any(rid == 1 for rid, _ in asked1))
        b.client.send([request(10, [4, 5, 6], 40)])  # domain 1 too: now both have one row free
        b.run_until(b.finished(1))
        assert all(rid != 1 for rid, _ in asked0)  # never asked elsewhere while held
        rows = {a.request: rank for rank in (0, 1)
                for _, _, delta in b.workers[rank].fixture.plans_seen for a in delta.added}
        assert rows[1] == 1 and rows[9] == 0
        assert 1 in released0  # domain 0's ledger forgot it when it was admitted on domain 1
        b.run_until(b.finished(9, 10))
        assert b.errors() == [] and all(ledger.check() == [] for ledger in b.engine.ledgers)
