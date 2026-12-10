"""Run the Qwen routed MLP through a decode worker, using the same checkpoint for both arms."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from w8a8_expert_replay import HERE, replay


def expert_reference(hidden, expert):
    def quant(x):
        scale = x.abs().max() / 127
        scale = scale if scale > 0 else torch.tensor(1.)
        return (x / scale).round().clamp(-127, 127), scale

    def project(x, scale, name):
        return (torch.tensor(expert[name]).float() @ x) * scale * torch.tensor(expert[name + "_scales"])

    x, step = quant(hidden)
    mid = torch.nn.functional.silu(project(x, step, "gate")) * project(x, step, "up")
    x, step = quant(mid)
    return project(x, step, "down")


def prepare(case, path, pattern, top_k, normalize):
    from models.qwen38.config import Qwen3_5TextConfig

    experts = case["experts"]
    if len(experts) != 2:
        raise ValueError("the archived replay uses two experts")
    cfg = Qwen3_5TextConfig.from_hf(dict(hidden_size=2560, intermediate_size=640, vocab_size=32,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=16, rms_norm_eps=1e-6,
        linear_num_value_heads=1, linear_num_key_heads=1, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, full_attention_interval=1, num_experts=2, num_experts_per_tok=top_k, norm_topk_prob=normalize,
        moe_intermediate_size=640))
    active = [i for i, enabled in enumerate(case["active"]) if enabled and any(case["tokens"][i])]
    # Repeat nonzero active rows to the measured 14-row boundary. Router weights are constructed.
    source = [active[i % len(active)] for i in range(14)]
    hidden = torch.zeros(14, cfg.hidden_size)
    for row, idx in enumerate(source):
        hidden[row, :2] = torch.tensor(case["tokens"][idx]) * case["token_scales"][idx]
    prefix = "model.layers.0.mlp."
    router = torch.zeros(2, cfg.hidden_size)
    axis = 0 if pattern == "balanced" else 1
    router[:, axis] = torch.tensor([1., -1.])
    tensors = {prefix + "gate.weight": router}
    for i, expert in enumerate(experts):
        for name in ("gate", "up", "down"):
            dims = (2560, 640) if name == "down" else (640, 2560)
            matrix = torch.zeros(dims, dtype=torch.int8)
            matrix[:2, :2] = torch.tensor(expert[name], dtype=torch.int8)
            scales = torch.ones(dims[0], 1)
            scales[:2, 0] = torch.tensor(expert[name + "_scales"])
            key = f"{prefix}experts.{i}.{name}_proj."
            tensors[key + "weight"] = matrix
            tensors[key + "weight_scale"] = scales
    save_file(tensors, str(path))
    # Independent small-dimensional oracle; never reads the packed loader output.
    first = (hidden[:, axis] < 0).long()
    ids = torch.stack([first, 1 - first], dim=1)[:, :top_k]
    # For two logits (+x, -x), the winner's probability is sigmoid(2 * abs(x)).
    winner = torch.sigmoid(2 * hidden[:, axis].abs().double())
    probabilities = torch.stack([winner, 1 - winner], dim=1)[:, :top_k]
    if normalize:
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
    probabilities = probabilities.float()
    expected = torch.zeros_like(hidden)
    for row, choices in enumerate(ids.tolist()):
        for slot, idx in enumerate(choices):
            expected[row, :2] += probabilities[row, slot] * expert_reference(hidden[row, :2], experts[idx])
    return cfg, hidden, ids, probabilities, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--model-units", required=True, type=Path, help="patched qwen38 package units directory")
    parser.add_argument("--pattern", choices=["balanced", "skewed"], required=True)
    parser.add_argument("--top-k", type=int, choices=(1, 2), default=1)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="renormalize the selected expert probabilities")
    parser.add_argument("--device", choices=["cpu", "npu"], default="cpu")
    parser.add_argument("--p71-library", type=Path)
    parser.add_argument("--live-cycle", action="store_true", help="Run baseline, P71 and restored baseline on one resident worker")
    parser.add_argument("--timing-steps", type=int, default=0, help="Measure repeated local worker steps after three warmups per arm")
    parser.add_argument("--packed-trial", action="store_true", help="Include the NPU packed gate/up and a restored baseline")
    args = parser.parse_args()
    if args.packed_trial and not (args.device == "npu" and args.live_cycle):
        parser.error("--packed-trial requires a live NPU cycle")
    if args.timing_steps < 0 or (args.timing_steps and not args.live_cycle):
        parser.error("--timing-steps requires --live-cycle and a nonnegative count")
    npu = args.device == "npu"
    if npu != bool(args.p71_library):
        parser.error("NPU A/B requires --device npu and --p71-library together")
    sys.path.insert(0, str(args.model_units.resolve(strict=True)))
    case = json.loads(args.fixture.read_bytes())
    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "layer.safetensors"
        cfg, hidden, ids, probabilities, expected = prepare(case, checkpoint, args.pattern, args.top_k, args.normalize)
        def inputs(_, path, device):
            copyfile(checkpoint, path)
            return SimpleNamespace(cfg=cfg, hidden=hidden.to(device))

        report = {"fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  "top_k": args.top_k, "normalize": args.normalize,
                  "device": args.device, "pattern": args.pattern, "shape": list(hidden.shape), "arms": {}}
        tokens = {"tokens": list(range(len(hidden)))}
        cycle = replay(tokens, args.device, native_npu=npu, p71_library=args.p71_library,
                       cpu_p71=not npu, inputs=inputs, model_unit=HERE / "qwen_w8a8_layer",
                       live_cycle=True, timing_steps=args.timing_steps, packed_trial=args.packed_trial) if args.live_cycle else None
        for arm in (cycle if cycle else ("baseline", "candidate")):
            candidate = arm == "candidate"
            solution = (("ascend.p71_gate_up" if candidate else "ascend.native_experts") if npu else
                        ("cpu.p71_tiles" if candidate else "reference.w8a8_experts"))
            result = cycle[arm] if cycle else replay(tokens, args.device, expected_solution=solution,
                            p71_library=args.p71_library if candidate else None, native_npu=npu,
                            cpu_p71=candidate and not npu, inputs=inputs, model_unit=HERE / "qwen_w8a8_layer")
            observed = torch.tensor(result.pop("outputs"))
            oracle = torch.zeros_like(expected) if arm == "skip" else expected
            torch.testing.assert_close(observed, oracle, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(torch.tensor(result["route_probabilities"]), probabilities, rtol=1e-6, atol=1e-6)
            assert result["expert_ids"] == ids.tolist()
            assert result["tokens_per_expert"] == ([0, 0] if arm == "skip" else ids.flatten().bincount(minlength=2).tolist())
            assert result["worker"]["sampled_tokens"] == oracle.argmax(-1).tolist()
            report["arms"][arm] = {**result, "max_abs_error": float((observed - oracle).abs().max())}
            if arm in ("restored", "after_skip", "after_packed", "after_grouped", "after_gmm", "after_planned"):
                torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
            elif candidate:
                torch.testing.assert_close(observed, baseline, rtol=1e-6, atol=1e-6)
                report["ab_max_abs_error"] = float((observed - baseline).abs().max())
            elif arm == "baseline":
                baseline = observed
        args.result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
