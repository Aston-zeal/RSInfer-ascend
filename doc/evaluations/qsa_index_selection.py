"""Check Ascend compressed-group selection against an independent FP32 CPU oracle."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch


@torch.inference_mode()
def check(length, rows, page_size, seed):
    from importlib import import_module

    import_module("cloud_ops_turbo")
    op = torch.ops.cloud_ops_turbo.cloud_lightning_indexer_v2
    count = (length // 4 + page_size - 1) // page_size
    gen = torch.Generator().manual_seed(seed)
    query = torch.randn(rows, 4, 128, generator=gen).bfloat16()
    pages = torch.randn(count, page_size, 1, 128, generator=gen).bfloat16()
    mapping = torch.randperm(count, generator=gen)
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
    attention_logits = torch.randn(length, generator=gen)
    values = torch.randn(length, 128, generator=gen).bfloat16()
    for row in range(rows):
        groups = (length - rows + row + 1) // 4
        scores = (query[row].float() @ logical[:groups].float().T).clamp_min(0).sum(0)
        top = scores.topk(512)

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
    args = parser.parse_args()
    cases = []
    for length in (2052, 12288, 12987):
        for rows in (1, 4):
            for size in (192, 384):
                cases.append(check(length, rows, size, 773 + size))
                args.output.write_text(
                    json.dumps(
                        {
                            "input": "seeded_bf16_index_queries_and_compressed_keys",
                            "cases": cases,
                        },
                        indent=2,
                    )
                    + "\n"
                )
