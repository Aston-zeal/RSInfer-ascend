# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapted from vllm-ascend 70c4006cd86b4a53fba11e9481d7828ea706360a,
vllm_ascend/ops/triton/qwen4_exp/qsa.py. Loaded only by the BF16 Ascend candidate.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_kernel(x, gate, out, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    logits = tl.load(gate + offsets, mask=valid, other=0.0).to(tl.float32)
    scale = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(x + offsets, mask=valid, other=0.0)
    tl.store(out + offsets, values * scale, mask=valid)


def launch(x, gate):
    x, gate = x.contiguous(), gate.contiguous()
    out = torch.empty_like(x)
    if x.numel():
        block = 1024
        _gate_kernel[(triton.cdiv(x.numel(), block),)](x, gate, out, x.numel(), BLOCK=block)
    return out
