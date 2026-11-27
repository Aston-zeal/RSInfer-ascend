"""The hierarchical prefix cache through the real scheduler and real workers (doc/specs/2026-11-27-hicache.md):
checkpoints the GPU cache made are backed up to the workers' host memory; once the GPU cache lost them
(flushed, as after a change), a request whose prompt begins with one waits for it to come back and then
generates what HF generates for the whole prompt (fp32: token for token). With a shared store, a second
engine that never computed the prompt gets it from there."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from core.contracts.columns import Column
from core.contracts.requests import NewRequest
from core.contracts.sampling import SamplingParams
from core.state.alloc.hierarchy import HierarchicalLedger
from tests.units.hicache import fake_mooncake
from tests.units.scheduler.support import Bed
from tests.units.support.worker import hf_greedy, hf_model, save_checkpoint, tiny_config
from tests.units.worker.support import RealWorker, stack
from unit.runtime import ReloadPlan
from unit.runtime.proxy import provision_of

PREFIX = [(5 * i + 1) % 97 for i in range(90)]
FIRST = {1: [*PREFIX, 3, 4, 5]}
LATER = {2: [*PREFIX[:80], 9, 8, 7, 6, 5, 4, 3, 2, 1, 11, 12, 13], 3: [*PREFIX, 3, 4, 5], 4: [*PREFIX[:64], 9, 8]}
"""Request 4 computes 2 tokens after the cached 64: the GDN state fades within a few dozen tokens with
these weights, so without the restored state its tokens would not be HF's."""
STEPS = 6
CONFIG: dict[str, Any] = {"batch.max_context_len": 128}
HICACHE: dict[str, Any] = {"hicache.capacity_bytes": 8 << 20, "hicache.min_restore_tokens": 16}
WORKER: dict[str, Any] = {**CONFIG, "state.kv.pages": 160, "state.gdn.slots": 20}
STORE: dict[str, Any] = {"hicache.storage": "mooncake", "hicache.mooncake_master": "fake-master:0",
                         "hicache.mooncake_local_hostname": "worker-a"}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, Any]:
    cfg = tiny_config()
    model = hf_model(cfg)
    return cfg.to_dict(), save_checkpoint(model, tmp_path_factory.mktemp("ckpt")), model


def greedy(prompts: dict[int, list[int]]) -> Sequence[NewRequest]:
    return [NewRequest(rid, Column.of("i64", p), SamplingParams(temperature=0.0, seed=rid), STEPS)
            for rid, p in prompts.items()]


def ledger(b: Bed) -> HierarchicalLedger:
    found = provision_of(cast(Any, b.engine.ledger)).target()
    assert isinstance(found, HierarchicalLedger)
    return found


def host(worker: RealWorker) -> Any:
    """The worker's host cache service itself (not a proxy to it)."""
    def find(w: RealWorker) -> Any:
        assert w.runtime is not None
        proxy = w.runtime.lookup("state.host_cache@1")
        assert proxy is not None
        return provision_of(proxy).target()
    return worker.call(find)


def settle(b: Bed, workers: Sequence[RealWorker], also: Callable[[], bool] = lambda: True) -> None:
    """Nothing in the engine, no copy or transfer in flight anywhere."""
    def quiet() -> bool:
        return b.idle() and not ledger(b).pending and all(
            not (lambda h: h.pending or h.publishing)(host(w)) for w in workers) and also()
    b.run_until(quiet, timeout=30, what="cache settled")


def generation_of(worker: RealWorker, unit: str) -> int:
    assert worker.runtime is not None
    return next(u.generation for u in worker.runtime.snapshot().units if u.unit == unit)


@pytest.mark.parametrize("overlap", [False, True])
def test_a_prefix_the_gpu_cache_lost_comes_back_from_host_memory_and_follows_hf(
        checkpoint: tuple[dict[str, Any], Path, Any], overlap: bool) -> None:
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in {**FIRST, **LATER}.items()}
    with stack(checkpoint[0], checkpoint[1], overlap=overlap, token_budget=128,
               sched={"alloc.radix_cache": True, **CONFIG, **HICACHE}, **{**WORKER, **HICACHE}) as (b, workers):
        settle(b, workers, lambda: ledger(b).client.synced)  # backups start once every rank told what it holds
        b.client.send(greedy(FIRST))
        b.run_until(b.finished(*FIRST), timeout=60)
        settle(b, workers)
        cached = ledger(b).stats["backups"]
        assert cached >= 1 and host(workers[0]).stats["backups"] == cached
        ledger(b).flush()  # the GPU cache is gone, as after a change; host memory keeps the checkpoints
        settle(b, workers, lambda: ledger(b).client.synced)
        assert [ledger(b).match(rid, p) for rid, p in LATER.items()] == [0, 0, 0]
        b.client.send(greedy(LATER))
        b.run_until(b.finished(*LATER), timeout=60)
        assert {rid: b.client.outputs[rid].tokens for rid in want} == want
        assert ledger(b).stats["restored"] >= 1 and host(workers[0]).stats["restores"] == ledger(b).stats["restored"]
        assert all(w.loop.failures == 0 for w in workers) and b.engine.loop.report().fault is None
        settle(b, workers)
        assert ledger(b).check() == []


def test_without_the_host_tier_the_flushed_prefix_is_computed_again(checkpoint: tuple[dict[str, Any], Path, Any]) -> None:
    """The control of the test above: the same requests with the host tier off restore nothing and
    still follow HF (the cache never changes what is generated)."""
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in LATER.items()}
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched={"alloc.radix_cache": True, **CONFIG},
               **WORKER) as (b, _):
        b.client.send(greedy(FIRST))
        b.run_until(b.finished(*FIRST), timeout=60)
        b.run_until(b.idle, timeout=10)
        b.engine.ledger.flush()
        b.client.send(greedy(LATER))
        b.run_until(b.finished(*LATER), timeout=60)
        assert {rid: b.client.outputs[rid].tokens for rid in want} == want
        assert not isinstance(provision_of(cast(Any, b.engine.ledger)).target(), HierarchicalLedger)


def test_an_engine_that_never_computed_a_prompt_takes_its_prefix_from_the_shared_store(
        checkpoint: tuple[dict[str, Any], Path, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = fake_mooncake.install(monkeypatch)
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in LATER.items()}
    tiers = {**HICACHE, **STORE}
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched={"alloc.radix_cache": True, **CONFIG, **tiers},
               **{**WORKER, **tiers}) as (b, workers):
        settle(b, workers, lambda: ledger(b).client.synced)  # backups start once every rank told what it holds
        b.client.send(greedy(FIRST))
        b.run_until(b.finished(*FIRST), timeout=60)
        settle(b, workers)
        assert host(workers[0]).stats["published"] == ledger(b).stats["backups"] >= 1
    metas = cluster.puts("cpmeta")
    assert metas and all(cluster.puts("kv").count(k) == 1 for k in set(cluster.puts("kv")))
    # every checkpoint's metadata went in after its pages and its slot state
    order = [k for _, k in cluster.log if _ == "put"]
    for meta in metas:
        key = meta.rsplit(":", 1)[1]
        slot = next(k for k in order if k.endswith(f":slot:{key}"))
        assert order.index(slot) < order.index(meta)
    assert cluster.open == 0 and all(not r for r in cluster.registered.values())  # closed, buffers given back

    second: dict[str, Any] = {**WORKER, **tiers, "hicache.mooncake_local_hostname": "worker-b"}
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched={"alloc.radix_cache": True, **CONFIG, **tiers},
               **second) as (b, workers):
        settle(b, workers, lambda: ledger(b).client.synced)
        b.client.send(greedy(LATER))
        b.run_until(b.finished(*LATER), timeout=60)
        assert {rid: b.client.outputs[rid].tokens for rid in want} == want
        assert ledger(b).stats["fetched"] >= 1 and host(workers[0]).stats["fetches"] >= 1
        settle(b, workers)
        assert ledger(b).check() == []


def test_a_reload_of_the_executor_keeps_the_host_cache_and_its_store_client(
        checkpoint: tuple[dict[str, Any], Path, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A hot change of a logic unit (the executor here) re-attaches the stores: the host memory keeps its
    checkpoints, the store's client stays connected with its buffers registered, and a flushed prefix
    still comes back from host memory."""
    cluster = fake_mooncake.install(monkeypatch)
    want = {rid: hf_greedy(checkpoint[2], p, STEPS)[0] for rid, p in LATER.items()}
    tiers = {**HICACHE, **STORE}
    with stack(checkpoint[0], checkpoint[1], token_budget=128, sched={"alloc.radix_cache": True, **CONFIG, **tiers},
               **{**WORKER, **tiers}) as (b, workers):
        settle(b, workers, lambda: ledger(b).client.synced)  # backups start once every rank told what it holds
        b.client.send(greedy(FIRST))
        b.run_until(b.finished(*FIRST), timeout=60)
        settle(b, workers)
        before = host(workers[0])
        kept = dict(before.index.entries)
        identity = before.identity
        setups = [k for call, k in cluster.log if call == "setup"]

        def reload_executor(w: RealWorker) -> None:
            assert w.runtime is not None
            spec = w.runtime.spec_of("executors.pytorch")
            assert spec is not None
            w.loop.quiesce()
            w.runtime.reload(ReloadPlan(units_to_reload=[spec])).unwrap()

        generation = workers[0].call(lambda w: generation_of(w, "state.host_cache"))
        workers[0].call(reload_executor)
        assert workers[0].call(lambda w: generation_of(w, "state.host_cache")) == generation
        after = host(workers[0])
        assert after is before and dict(after.index.entries) == kept and after.identity == identity
        assert [k for call, k in cluster.log if call == "setup"] == setups and cluster.open == 1
        assert all(cluster.registered.values())
        ledger(b).flush()
        settle(b, workers, lambda: ledger(b).client.synced)
        b.client.send(greedy(LATER))
        b.run_until(b.finished(*LATER), timeout=60)
        assert {rid: b.client.outputs[rid].tokens for rid in want} == want
        assert ledger(b).stats["restored"] >= 1
