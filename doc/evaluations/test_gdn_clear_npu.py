"""Run explicitly against an installed Qwen workspace on an Ascend NPU."""

import torch
import torch_npu  # noqa: F401  (register the NPU backend)

from state.gdn_slots.unit import MambaPool


def test_clear_large_gdn_slots() -> None:
    # Match the FP32 pool that exposed incomplete index_fill_ writes on Ascend.
    temporal = torch.empty((48, 92, 48, 128, 128), dtype=torch.float32, device="npu")
    conv = torch.ones((48, 92, 4, 3), device="npu")
    pool = MambaPool(platform=None, size=91, conv=conv, temporal=temporal)
    for items in ([90], [0], [0, 90]):
        conv.fill_(1)
        for layer in temporal:
            for slot in (0, 1, 90, 91):
                layer[slot].fill_(1)

        pool.clear(items)

        expected = torch.ones_like(conv, device="cpu")
        for item in items:
            expected[:, item + 1].zero_()
        assert torch.equal(conv.cpu(), expected)
        for i, layer in enumerate(temporal):
            for slot in (0, 1, 90, 91):
                value = 0 if slot - 1 in items else 1
                assert (layer[slot].cpu() == value).all(), (items, i, slot)
