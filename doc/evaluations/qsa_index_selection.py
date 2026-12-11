"""Check Ascend compressed-group selection against an independent FP32 CPU oracle."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch


@torch.inference_mode()
def check(length, rows, page_size, seed, capture=None):
    from importlib import import_module

    import_module("cloud_ops_turbo")
    op = torch.ops.cloud_ops_turbo.cloud_lightning_indexer_v2
    count = (length // 4 + page_size - 1) // page_size
    gen = torch.Generator().manual_seed(seed)
    if capture is None:
        query = torch.randn(rows, 4, 128, generator=gen).bfloat16()
        pages = torch.randn(count, page_size, 1, 128, generator=gen).bfloat16()
        mapping = torch.randperm(count, generator=gen)
    else:
        mapping = torch.randperm(count, generator=gen)
        if (
            capture["ratio"] != 4
            or length > len(capture["query"])
            or capture["query"].shape[1:] != (4, 128)
            or capture["compressed_keys"].shape[0] < length // 4
        ):
            raise ValueError("incompatible or too short checkpoint capture")
        query = capture["query"][length - rows : length].contiguous()
        logical_keys = torch.zeros(count * page_size, 128, dtype=torch.bfloat16)
        logical_keys[: length // 4] = capture["compressed_keys"][: length // 4]
        pages = torch.empty(count, page_size, 1, 128, dtype=torch.bfloat16)
        pages[mapping] = logical_keys.reshape_as(pages)
    logical = pages[mapping].reshape(-1, 128)
    q, cache, table = query.npu(), pages.npu(), mapping.int().npu().unsqueeze(0)
    qlen = torch.tensor([rows], dtype=torch.int32, device="npu")
    klen = torch.tensor([length], dtype=torch.int32, device="npu")

    def fused():
        return op(
            q,
            cache,
            None,
            actual_seq_lengths_query=qlen,
            actual_seq_lengths_key=klen,
            block_table=table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=512,
            sparse_mode=4,
            pre_tokens=2**63 - 1,
            next_tokens=2**63 - 1,
            return_value=False,
        )[0].reshape(rows, -1)

    positions = torch.arange(length - rows + 1, length + 1, device="npu") // 4
    columns = torch.arange(count * page_size, device="npu")

    def eager():
        keys = cache.index_select(0, table.flatten()).reshape(-1, 128).float()
        scores = (q.float() @ keys.T).clamp_min(0).sum(1)
        scores.masked_fill_(columns[None, :] >= positions[:, None], -torch.inf)
        return scores.topk(512, dim=1).indices

    timings = {"eager": [], "fused": []}
    validations = []
    observed = {k: fn().cpu() for k, fn in (("eager", eager), ("fused", fused))}
    # Separate, seeded attention scores and values expose differences between equally
    # ranked index groups. Sort logical ids so accumulation order is identical.
    if capture is None:
        attention_logits = torch.randn(length, generator=gen)
        values = torch.randn(length, 128, generator=gen).bfloat16()
    else:
        values = capture["head_value"][:length]
        keys = capture["head_key"][:length].float()
    for row in range(rows):
        groups = (length - rows + row + 1) // 4
        scores = (query[row].float() @ logical[:groups].float().T).clamp_min(0).sum(0)
        top = scores.topk(512)

        if capture is not None:
            head_query = capture["head_query"][length - rows + row].float()
            attention_logits = (keys @ head_query) * head_query.numel() ** -0.5

        def attention(group_ids):
            tokens = (group_ids[:, None] * 4 + torch.arange(4)).flatten()
            tail = torch.arange(groups * 4, length - rows + row + 1)
            keep = torch.cat((tokens, tail)).sort().values
            return (attention_logits[keep].softmax(0) @ values[keep].float()).bfloat16()

        expected = attention(top.indices)
        for name, ids in observed.items():
            unique = ids[row].long().unique()
            legal = bool(
                len(unique) == 512 and unique.min() >= 0 and unique.max() < groups
            )
            invalid = int((scores[unique] < top.values[-1]).sum()) if legal else None
            validations.append(
                dict(
                    row=row,
                    backend=name,
                    legal=legal,
                    below_cutoff=invalid,
                    diagnostic_attention_mismatches=int(
                        (attention(unique) != expected).sum()
                    )
                    if legal
                    else None,
                    cutoff_ties=int((scores == top.values[-1]).sum()),
                    missing=len(set(top.indices.tolist()) - set(unique.tolist())),
                )
            )
    for name in ("eager", "fused", "fused", "eager") * 2:
        fn = eager if name == "eager" else fused
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(16):
            fn()
        torch.npu.synchronize()
        timings[name].append((time.perf_counter() - start) * 1000 / 16)
    return dict(
        length=length,
        rows=rows,
        page_size=page_size,
        seed=seed,
        checks=validations,
        samples_ms=timings,
        median_ms={k: median(v) for k, v in timings.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--capture",
        type=Path,
        help="use checkpoint-derived queries and compressed keys",
    )
    parser.add_argument(
        "--sweep",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="scan inclusive visible lengths in batches of up to 16 rows on 384-slot pages",
    )
    args = parser.parse_args()
    capture = (
        torch.load(args.capture, map_location="cpu", weights_only=True)
        if args.capture
        else None
    )
    if args.sweep:
        first, last = args.sweep
        if first < 2048 or last < first or (capture and last > len(capture["query"])):
            parser.error("invalid length range for a full 512-group selection")
        tests = [
            (min(i + 15, last), min(16, last - i + 1), 384)
            for i in range(first, last + 1, 16)
        ]
    else:
        tests = [
            (length, rows, size)
            for length in (2052, 12288, 12987)
            for rows in (1, 4)
            for size in (192, 384)
        ]
    cases = []
    for length, rows, size in tests:
        cases.append(check(length, rows, size, 773 + size, capture))
        args.output.write_text(
            json.dumps(
                {
                    "input": "checkpoint_query_and_compressed_keys"
                    if capture
                    else "seeded_bf16_index_queries_and_compressed_keys",
                    "diagnostic_attention": "checkpoint_head_zero_pre_gate"
                    if capture
                    else "seeded_logits_and_values",
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
