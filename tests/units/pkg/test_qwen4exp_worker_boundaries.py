"""Load the installed unit manifests in a real worker runtime and exercise both boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import torch

from core.common.ids import HostId, Identity, ProcId
from core.common.manifest import load_manifest
from platforms.fake import FakePlatform
from unit.runtime import InstanceState, ProcessPlan, UnitRuntime, UnitSpec


def test_installed_boundaries(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    ws = tmp_path / "ws"
    reference = Path(
        os.environ.get(
            "RSINFER_REFERENCE_PACKAGE",
            root / "upstream-packages/packages/kernels/reference",
        )
    )
    subprocess.run(
        [
            sys.executable,
            str(root / "deploy/rsinfer.py"),
            "pkg",
            "install",
            "qwen4exp",
            str(reference.resolve()),
            "-w",
            str(ws),
            "--registry",
            str(root / "deploy/packages"),
            "--device",
            "cpu",
            "--mode",
            "copy",
            "--no-builtin",
            "--no-probe-runtimes",
        ],
        check=True,
    )
    env = dict(os.environ, PYTHONPATH=str(root / "engine"))
    subprocess.run([sys.executable, __file__, str(ws)], env=env, check=True)


def check_worker(ws: Path) -> None:
    engine = ws / "engine"
    specs = [
        UnitSpec(load_manifest(engine / path / "unit.toml").unwrap())
        for path in (
            "core/kernels",
            "kernels/hc",
            "kernels/reference",
            "kernels/w8a8",
            "models/qwen4exp",
        )
    ]
    proc = ProcId(HostId("local"), "worker", 0)
    rt = UnitRuntime(proc, platform=FakePlatform())
    rt.load_process_plan(
        ProcessPlan(proc, Identity("boundary-cpu"), specs, code_root=str(engine))
    ).unwrap()
    assert all(
        state is InstanceState.ACTIVE for state in rt.snapshot().states().values()
    )
    svc = rt.lookup("model.qwen4exp.boundaries@1")
    assert svc is not None
    hf = dict(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=dict(hidden_size=4, hc_count=2, vocab_size=7, rms_norm_eps=1e-6),
        vision_config=dict(out_hidden_size=4, spatial_merge_size=2),
        image_token_id=42,
    )
    e = torch.arange(28, dtype=torch.bfloat16).view(7, 4)
    x = svc.prefill(hf, torch.tensor([1, 42]), e, [(1, (1, 2, 2), e[:1])])
    assert torch.equal(x, e[[1, 0]].repeat(1, 2))
    z = svc.logits(hf, x, e.new_zeros(8), e.new_zeros(3, 8), e.new_zeros(8, 3), e)
    assert z.shape == (2, 7) and z.dtype == torch.float32 and z.isfinite().all()
    weights = {}
    for branch in ("attn", "mlp"):
        for key, shape in {
            "hc_norm": (8,),
            "input_mix_weight_up": (8, 3),
            "input_mix_weight_down": (3, 8),
            "block_inject_weight": (2, 8),
        }.items():
            weights[f"{branch}_hyper_connection.{key}.weight"] = e.new_zeros(shape)
    for key, shape in {
        "in_proj_qkv": (6, 4),
        "in_proj_z": (2, 4),
        "in_proj_a": (1, 4),
        "in_proj_b": (1, 4),
        "conv1d": (6, 1, 3),
        "norm": (2,),
        "out_proj": (4, 2),
    }.items():
        weights[f"linear_attn.{key}.weight"] = e.new_zeros(shape)
    weights["linear_attn.A_log"] = e.new_zeros(1).float()
    weights["linear_attn.dt_bias"] = e.new_zeros(1)
    text = dict(
        hc_count=2,
        rms_norm_eps=1e-6,
        linear_num_value_heads=1,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
    )
    block = svc.linear_decode_block(text, weights.__getitem__, torch.ones_like)
    result, _ = block.step(x[:1], block.initial_state())
    torch.testing.assert_close(result, x[:1] + 1, atol=0, rtol=0)


if __name__ == "__main__":
    check_worker(Path(sys.argv[1]))
