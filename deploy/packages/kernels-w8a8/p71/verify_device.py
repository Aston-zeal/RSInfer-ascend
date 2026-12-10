"""Check the compiled device projection against integer CPU results before profiling."""
import argparse
from importlib import import_module
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    torch_npu = import_module("torch_npu")
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    gen = torch.Generator().manual_seed(71)
    rows, gate, up = [torch.randint(-128, 128, (n, 2560), dtype=torch.int8, generator=gen)
                      for n in (17, 640, 640)]
    def nd(x):
        return torch_npu.npu_format_cast(x.to("npu").contiguous(), 2)
    left, right = nd(gate), nd(up)
    for n in (1, 14, 16, 17):
        outputs = []
        for chunk in rows[:n].split(16):
            padded = torch.nn.functional.pad(chunk, (0, 0, 0, 16 - len(chunk)))
            out = torch.ops.rsinfer_ascend.p71_gate_up(nd(padded), left, right)
            if out.dtype != torch.int32 or out.device != left.device or out.shape != (16, 1280):
                raise RuntimeError("unexpected native output ABI")
            outputs.append(out.cpu()[:len(chunk)])
        expected = torch.cat([rows[:n].int() @ w.int().T for w in (gate, up)], dim=1)
        torch.testing.assert_close(torch.cat(outputs), expected, atol=0, rtol=0)
        print(f"{n} rows passed")


if __name__ == "__main__":
    main()
