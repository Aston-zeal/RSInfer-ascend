"""Exercise an installed hybrid Qwen model on CPU or NPU against an independent CPU model."""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]


class ReferenceExperts(torch.nn.Module):
    """Two small W8A8 experts, evaluated as individual rows in the HF oracle."""
    def __init__(self, width, inner, generator, floating_shared=False):
        super().__init__()
        self.router = torch.randn(2, width, generator=generator) * 0.1
        self.shared_gate = torch.randn(1, width, generator=generator) * 0.1
        self.weights = {}
        for i in range(3):
            for name in ("gate", "up", "down"):
                channels = inner if i < 2 else inner * 2
                shape = (width, channels) if name == "down" else (channels, width)
                bank = f"experts.{i}" if i < 2 else "shared_expert"
                key = f"{bank}.{name}_proj."
                if i == 2 and floating_shared:
                    self.weights[key + "weight"] = torch.randn(shape, generator=generator) * 0.05
                    continue
                self.weights[key + "weight"] = torch.randint(-16, 17, shape, dtype=torch.int8, generator=generator)
                self.weights[key + "weight_offset"] = torch.zeros(shape[0], 1)
                self.weights[key + "weight_scale"] = 0.01 * (1 + torch.rand(shape[0], generator=generator))

    def forward(self, hidden):
        result = []
        for x in hidden.flatten(0, -2):
            probs = (self.router @ x).softmax(0)
            probs = torch.cat((probs, (self.shared_gate @ x).sigmoid()))
            combined = torch.zeros_like(x)
            for expert, probability in enumerate(probs):
                def project(value, name):
                    scale = value.abs().max() / 127
                    scale = torch.where(scale == 0, 1., scale)
                    bank = f"experts.{expert}" if expert < 2 else "shared_expert"
                    key = f"{bank}.{name}_proj."
                    if self.weights[key + "weight"].is_floating_point():
                        return self.weights[key + "weight"] @ value
                    accum = self.weights[key + "weight"].float() @ (value / scale).round().clamp(-127, 127)
                    return accum * scale * self.weights[key + "weight_scale"]

                mid = torch.nn.functional.silu(project(x, "gate")) * project(x, "up")
                combined += probability * project(mid, "down")
            result.append(combined)
        return torch.stack(result).reshape_as(hidden)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("output", type=Path, help="new output directory")
    cli.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    cli.add_argument("--http-port", type=int, help="also check the Linux serve CLI and completions endpoint")
    cli.add_argument("--ep-pair", action="store_true", help="also serve on two ranks with expert sharding and MTP")
    cli.add_argument("--ep-devices", help="two assigned physical NPU IDs, e.g. 2,3; defaults to ASCEND_RT_VISIBLE_DEVICES")
    cli.add_argument("--fp32-shared", action="store_true", help="Use an FP32 shared expert with routed INT8 experts")
    args = cli.parse_args()
    pair_devices = args.ep_devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if args.ep_pair and args.device == "npu":
        ids = pair_devices.split(",")
        if len(ids) != 2 or not all(i.isdigit() for i in ids) or int(ids[0]) == int(ids[1]):
            cli.error("set --ep-devices to two distinct physical NPU IDs")
    elif args.ep_devices:
        cli.error("--ep-devices requires --device npu and --ep-pair")
    if args.ep_pair and not args.http_port:
        cli.error("--ep-pair requires --http-port")
    ws, out = args.workspace.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    engine = ws / "engine"
    os.environ["RSINFER_VERIFY_ENGINE"] = str(engine)
    sys.path[:0] = [str(engine), str(ROOT), str(ws / ".rsinfer/packages/qwen38/tests")]
    sys.path.append(str(ws / ".rsinfer/packages/qwen38"))
    from recipe import mtp_tensors
    from core.contracts.columns import Column
    from msgspec.structs import replace
    from _worker_support import Driver, Worker, hf_greedy, hf_model, tiny_config
    from tests.units.support.tokenizer import save_tokenizer
    from transformers import AutoTokenizer

    class EagerWorker(Worker):
        UNITS = tuple(unit for unit in Worker.UNITS if unit not in {
            "kernels.torch_graph", "kernels.triton", "kernels.cuda", "kernels.flashinfer"}) + ("kernels.w8a8",)

    hf_cfg = tiny_config()
    hf = hf_model(hf_cfg)
    cfg = hf_cfg.to_dict()
    cfg.update(architectures=["Qwen3_5ForCausalLM"], num_experts=2, num_experts_per_tok=2,
               moe_intermediate_size=32, shared_expert_intermediate_size=64, norm_topk_prob=True)
    weights = {k: v.contiguous() for k, v in hf.state_dict().items() if ".mlp." not in k}
    rng = torch.Generator().manual_seed(731)
    for index, layer in enumerate(hf.model.layers):
        ref = ReferenceExperts(cfg["hidden_size"], cfg["moe_intermediate_size"], rng, args.fp32_shared)
        layer.mlp = ref
        prefix = f"model.layers.{index}.mlp."
        weights[prefix + "gate.weight"] = ref.router
        weights[prefix + "shared_expert_gate.weight"] = ref.shared_gate
        weights.update({prefix + k: v for k, v in ref.weights.items()})
    checkpoint = out / "checkpoint"
    save_tokenizer(checkpoint, cfg["vocab_size"], eos_in_config=False)
    (checkpoint / "config.json").write_text(json.dumps(cfg))
    weights.update(mtp_tensors(cfg, torch.float32, 15))
    shards = checkpoint / "shards"
    shards.mkdir()
    index = {}
    for part, keys in enumerate((sorted(weights)[::2], sorted(weights)[1::2]), start=1):
        relative = f"shards/model-{part:05d}-of-00002.safetensors"
        save_file({key: weights[key] for key in keys}, str(checkpoint / relative))
        index.update(dict.fromkeys(keys, relative))
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    text = "w1 w2 w3 w4 w5"
    prompt = tokenizer.encode(text, add_special_tokens=False)
    expected_ids, expected_logits = hf_greedy(hf, prompt, 5)
    platform = None
    if args.device == "npu":
        from platforms.ascend_eager import AscendEagerPlatform
        platform = AscendEagerPlatform()
    histories = []
    report = {"device": args.device, "tokens": expected_ids, "steps": []}
    for chunk in (None, 2):
        worker = EagerWorker(cfg, platform, **{"qwen.shared_expert_fp32": args.fp32_shared, "weights.path": str(checkpoint), "plan.cuda_graph": "off"})
        try:
            driver = Driver(worker)
            request = driver.add(0, prompt)
            with worker.service("kernels.catalog@1").recording() as used:
                logits = driver.generate([0], 5, chunk)[0]
            solution = "ascend.native_experts" if platform else "reference.w8a8_experts"
            shared = "ascend.native_shared" if platform else "reference.w8a8_shared"
            assert solution in used and request.outputs == expected_ids
            if args.fp32_shared:
                assert shared not in used
                shared = "fp32"
            else:
                assert shared in used
            errors = []
            for actual, expected in zip(logits, expected_logits, strict=True):
                assert actual.device.type == args.device
                torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=2e-4, rtol=2e-4)
                errors.append(float((actual.cpu() - expected.cpu()).abs().max()))
            kv = worker.service("state.kv.paged@1")
            gdn = worker.service("state.gdn.slots@1")
            state = {}
            for i in range(cfg["num_hidden_layers"]):
                buffers = (kv if i in kv.k_buffer else gdn).bind(i).buffers()
                for key, tensor in buffers.items():
                    assert tensor.device.type == args.device
                    if i in kv.k_buffer:
                        slots = kv.slots(request.pages)[:request.computed]
                        state[i, key] = tensor[slots].cpu().clone()
                    else:
                        state[i, key] = tensor[gdn.indices([request.slot])].cpu().clone()
            assert all(torch.isfinite(t).all() and t.count_nonzero() > 0 for t in state.values())
            if histories:
                assert state.keys() == histories[0].keys()
                for key, value in state.items():
                    torch.testing.assert_close(value, histories[0][key], atol=2e-4, rtol=2e-4)
            histories.append(state)
            report["steps"].append(dict(chunk=chunk, epochs=driver.epoch, max_logit_errors=errors,
                                        state_tensors=len(state), solution=solution, shared=shared))
        finally:
            worker.close()

    report["mtp"] = []
    for depth in (2, 3):
        worker = EagerWorker(cfg, platform, **{"qwen.shared_expert_fp32": args.fp32_shared, "weights.path": str(checkpoint), "plan.cuda_graph": "off",
                             "spec.algorithm": "eagle", "spec.num_steps": depth - 1, "spec.num_draft_tokens": depth})
        try:
            driver = Driver(worker)
            request = driver.add(0, prompt)
            # Reserve enough pages for all speculation, including discarded draft positions.
            request.pages = list(range((len(prompt) + len(expected_ids) + depth + driver.page_size - 1) // driver.page_size))
            executor = worker.service("executor@1")
            tokens, counts, device_us = [], [], []
            while len(tokens) < len(expected_ids):
                prefill = not counts
                count = len(prompt) if prefill else 1
                delta, plan, state = driver.records({0: count})
                step = executor.submit(len(counts) + 1, delta, replace(plan, draft_tokens=depth, next_tokens=Column.of("i64", [-1])), state)
                sampled = step.finish()
                if not prefill and platform is not None:
                    device_us.append(step.stats().device_us)
                block = list(sampled.tokens.values())
                assert list(sampled.counts.values()) == [len(block)] and 1 <= len(block) <= depth
                if not prefill:
                    assert step.counts is not None
                tokens.extend(block)
                counts.append(len(block))
                request.known.extend(block)
                request.computed += count if prefill else len(block)
                request.previous = request.in_batch = True
                driver.full = False
            assert tokens[:len(expected_ids)] == expected_ids
            if not args.fp32_shared:  # Original seeded fixture exercises both accept and reject.
                assert 1 in counts[1:] and max(counts[1:]) > 1, counts
            report["mtp"].append({"verify_width": depth, "accepted_per_decode": counts[1:],
                                  "tokens": tokens[:len(expected_ids)], "decode_device_us": device_us})
        finally:
            worker.close()

    if args.http_port:
        run = out / "run"
        command = [sys.executable, str(ROOT / "deploy/rsinfer.py")]
        try:
            serve_args = ["serve", str(checkpoint), "-w", str(ws), "--device", args.device,
                "--run", str(run), "--port", str(args.http_port), "--name", "qwen-check", "--dtype", "f32",
                "--conv-dtype", "f32", "--max-context", "64", "--max-rows", "2", "--page-size", "4",
                "--cpu-bytes", "4194304", "--max-slots", "6", "--set", "state.kv.pages=32",
                "--timeout", "120", "--detach"]
            if args.fp32_shared:
                serve_args.extend(["--set", "qwen.shared_expert_fp32=true"])
            subprocess.run(command + serve_args, check=True)
            body = dict(model="qwen-check", prompt=text, temperature=0, max_tokens=len(expected_ids), ignore_eos=True)
            req = Request(f"http://127.0.0.1:{args.http_port}/v1/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            def check_request():
                with urlopen(req, timeout=120) as stream:
                    response = json.load(stream)
                    identity = stream.headers["x-engine-identity"]
                actual = response["choices"][0]["text"]
                assert actual == tokenizer.decode(expected_ids, skip_special_tokens=True), (actual, expected_ids)
                assert response["usage"]["completion_tokens"] == len(expected_ids)
                assert identity
                return identity, actual

            def apply(source, check=True):
                return subprocess.run(command + ["control", "apply", "--source", str(source), "--run", str(run)],
                                      check=check)

            before, report["http_text"] = check_request()
            candidate = out / "candidate"
            shutil.copytree(ws, candidate)
            unit = candidate / "engine/kernels/w8a8/unit.py"
            original = unit.read_text()
            alternate = original.replace("counts[expert] = rows.numel()", "counts[expert] = rows.shape[0]")
            assert alternate != original
            unit.write_text(alternate)
            apply(candidate)
            updated, _ = check_request()
            assert before != updated
            # Fail in candidate construction, after the control plane has started the change.
            unit.write_text(alternate.replace('        reference = "reference.w8a8_experts"',
                                              '        raise RuntimeError("injected W8A8 acceptance failure")'))
            failed = apply(candidate, check=False)
            assert failed.returncode != 0
            assert check_request()[0] == updated
            apply(ws)
            restored, _ = check_request()
            assert restored == before
            subprocess.run(command + ["sleep", "--wait-empty", "--run", str(run)], check=True)
            subprocess.run(command + ["wake", "--run", str(run)], check=True)
            awake, _ = check_request()
            report["http_identities"] = dict(baseline=before, candidate=updated, after_rejection=updated,
                                             restored=restored, awake=awake)
        finally:
            subprocess.run(command + ["stop", "--run", str(run)], check=True)
        if args.ep_pair:
            ep_run = out / "ep-run"
            ep_args = list(serve_args)
            ep_args[ep_args.index(str(run))] = str(ep_run)
            placement = ["--ranks", "2"] if args.device == "cpu" else ["--gpus", pair_devices]
            try:
                subprocess.run(command + ep_args + placement + ["--qwen-expert-parallel",
                               "--speculative-algorithm", "eagle", "--speculative-num-steps", "2",
                               "--speculative-num-draft-tokens", "3"], check=True)
                settings = json.loads((ep_run / "config.json").read_bytes())
                assert settings["qwen.expert_parallel"] and settings["comm.size"] == 2 and settings["sched.domains"] == 1
                assert settings["comm.device_backend"] == ("hccl" if args.device == "npu" else "gloo")
                _, report["ep_http_text"] = check_request()
                if args.device == "cpu":
                    flags = out / "ep-flags"
                    flags.mkdir(exist_ok=True)
                    switch = [sys.executable, str(ROOT / "doc/evaluations/experiment_flags.py"),
                              "--run", str(ep_run), "--flags", str(flags), "--once"]
                    marker = flags / "jump_moe.enabled"
                    for mode in ("skip_routed", "baseline"):
                        if mode == "baseline":
                            marker.unlink()
                        else:
                            marker.touch()
                        subprocess.run(switch, check=True)
                        state = json.loads((flags / "status.json").read_bytes())
                        assert state["state"] == "ready" and list(state["workers"].values()) == [mode, mode]
                        with urlopen(req, timeout=120) as stream:
                            response = json.load(stream)
                        assert response["usage"]["completion_tokens"] == len(expected_ids)
                    check_request()
            finally:
                subprocess.run(command + ["stop", "--run", str(ep_run)], check=True)
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
