"""Exercise a paired KV state declaration with native worker storage and scheduler page reuse."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
import time

import torch


@torch.inference_mode()
def run():
    from core.contracts.state import StateDecl
    from core.state.alloc.unit import JointLedger
    from kernels.w8a8.qsa import PairedKVSequence, attend_groups
    from platforms.ascend_eager import AscendEagerPlatform
    from state.kv_paged.unit import KVPool
    from functools import partial

    page, heads, kv, dim = 128, 24, 2, 256
    length = 12291
    pages = (length + page - 1) // page
    kind = "kv.paged"
    platform = AscendEagerPlatform()
    store = KVPool(platform, page, 2 * pages)
    decl = StateDecl(kind, 3, {"paired": ((page, 2, kv, dim), "bf16")}, "request", page)
    store.declare([decl])
    ledger = JointLedger([decl])
    ledger.set_capacity({kind: store.capacity()})
    buf = store.bind(3).buffers()["paired"].view(-1, page, 2, kv, dim)
    buf.fill_(float("nan"))

    def admit(req, step):
        if ledger.admit(req, [], length, step) is None:
            raise RuntimeError("could not reserve pages")
        items = ledger.items(req)[kind]
        mapping = torch.tensor(items, device=buf.device, dtype=torch.int32) + 1
        return items, PairedKVSequence(
            buf, mapping, partial(attend_groups, grouped=True)
        )

    torch.manual_seed(925)

    def data():
        return torch.randn(length, 2, kv, dim, dtype=buf.dtype).to(buf.device)

    rows = {r: data() for r in (1, 2, 3)}
    q = torch.randn(1, heads, dim, dtype=buf.dtype).to(buf.device)
    perm = torch.randperm(length // 4)[:512].sort().values.to(buf.device)
    checks = []

    def check(req, seq):
        n = seq.length
        groups = perm if n == length else torch.arange(n // 4, device=buf.device)
        tail = torch.arange(n // 4 * 4, n, device=buf.device)
        ids = torch.cat(
            ((groups[:, None] * 4 + torch.arange(4, device=buf.device)).flatten(), tail)
        )
        k, v = rows[req][ids].unbind(1)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.reshape(kv, -1, dim), k.transpose(0, 1), v.transpose(0, 1)
        ).reshape_as(q)
        torch.testing.assert_close(seq.attend(q, groups), expected, atol=0, rtol=0)
        checks.append([req, n])

    def advance(req, seq, n):
        k, v = rows[req][seq.length : n].unbind(1)
        seq.append(k, v)
        check(req, seq)

    first, a = admit(1, 1)
    second, b = admit(2, 1)
    if set(first) & set(second):
        raise RuntimeError("live requests share pages")
    for n in (1, 127, 128, 129, length):
        advance(1, a, n)
        advance(2, b, n)
    platform.synchronize(0)
    ledger.release(1, 1)
    ledger.retire(1)
    recycled, c = admit(3, 2)
    if set(recycled) != set(first):
        raise RuntimeError("did not exercise recycled pages")
    for n in (1, 2, 3, 4, 129, length):
        advance(3, c, n)
        check(2, b)

    samples = {k: [] for k in ("token", "group")}
    for mode in ("token", "group", "group", "token") * 3:
        for seq in (b, c):
            seq.attention = partial(attend_groups, grouped=mode == "group")
            check(2 if seq is b else 3, seq)
        platform.synchronize(0)
        start = time.perf_counter()
        for _ in range(32):
            b.attend(q, perm)
            c.attend(q, perm)
        platform.synchronize(0)
        samples[mode].append((time.perf_counter() - start) * 1000 / 64)
    if not buf[0].isnan().all().item():
        raise RuntimeError("scratch page was overwritten")
    ledger.release(2, 2)
    ledger.release(3, 2)
    ledger.retire(2)
    if ledger.check():
        raise RuntimeError(str(ledger.check()))
    store.free()
    med = {k: median(v) for k, v in samples.items()}
    return dict(
        checks=checks,
        recycled_pages=len(recycled),
        samples_ms=samples,
        median_ms=med,
        decision="keep_for_model_trial"
        if med["group"] < med["token"]
        else "retain_reference",
        scope="single-layer synthetic KV, alternating two live sequences, attention only",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.workspace.resolve() / "engine"))
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
