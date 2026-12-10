"""Exercise an installed hybrid Qwen model on CPU or NPU against an independent CPU model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]


class ReferenceExperts(torch.nn.Module):
    """Two small W8A8 experts, evaluated as individual rows in the HF oracle."""
    def __init__(self, width, inner, generator):
        super().__init__()
        self.router = torch.randn(2, width, generator=generator) * 0.1
        self.weights = {}
        for i in range(2):
            for name in ("gate", "up", "down"):
                shape = (width, inner) if name == "down" else (inner, width)
                key = f"experts.{i}.{name}_proj."
                self.weights[key + "weight"] = torch.randint(-16, 17, shape, dtype=torch.int8, generator=generator)
                self.weights[key + "weight_scale"] = 0.01 * (1 + torch.rand(shape[0], generator=generator))

    def forward(self, hidden):
        result = []
        for x in hidden.flatten(0, -2):
            probs = (self.router @ x).softmax(0)
            combined = torch.zeros_like(x)
            for expert, probability in enumerate(probs):
                def project(value, name):
                    scale = value.abs().max() / 127
                    scale = torch.where(scale == 0, 1., scale)
                    key = f"experts.{expert}.{name}_proj."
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
    args = cli.parse_args()
    ws, out = args.workspace.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    engine = ws / "engine"
    os.environ["RSINFER_VERIFY_ENGINE"] = str(engine)
    sys.path[:0] = [str(engine), str(ROOT), str(ws / ".rsinfer/packages/qwen38/tests")]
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
               moe_intermediate_size=32, norm_topk_prob=True)
    weights = {k: v.contiguous() for k, v in hf.state_dict().items() if ".mlp." not in k}
    rng = torch.Generator().manual_seed(731)
    for index, layer in enumerate(hf.model.layers):
        ref = ReferenceExperts(cfg["hidden_size"], cfg["moe_intermediate_size"], rng)
        layer.mlp = ref
        prefix = f"model.layers.{index}.mlp."
        weights[prefix + "gate.weight"] = ref.router
        weights.update({prefix + k: v for k, v in ref.weights.items()})
    checkpoint = out / "checkpoint"
    save_tokenizer(checkpoint, cfg["vocab_size"], eos_in_config=False)
    (checkpoint / "config.json").write_text(json.dumps(cfg))
    save_file(weights, str(checkpoint / "model.safetensors"))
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
        worker = EagerWorker(cfg, platform, **{"weights.path": str(checkpoint), "plan.cuda_graph": "off"})
        try:
            driver = Driver(worker)
            request = driver.add(0, prompt)
            with worker.service("kernels.catalog@1").recording() as used:
                logits = driver.generate([0], 5, chunk)[0]
            solution = "ascend.native_experts" if platform else "reference.w8a8_experts"
            assert solution in used and request.outputs == expected_ids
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
                                        state_tensors=len(state), solution=solution))
        finally:
            worker.close()

    if args.http_port:
        run = out / "run"
        command = [sys.executable, str(ROOT / "deploy/rsinfer.py")]
        try:
            subprocess.run(command + ["serve", str(checkpoint), "-w", str(ws), "--device", args.device,
                "--run", str(run), "--port", str(args.http_port), "--name", "qwen-check", "--dtype", "f32",
                "--conv-dtype", "f32", "--max-context", "64", "--max-rows", "2", "--page-size", "4",
                "--cpu-bytes", "4194304", "--max-slots", "6", "--set", "state.kv.pages=32",
                "--timeout", "120", "--detach"], check=True)
            body = dict(model="qwen-check", prompt=text, temperature=0, max_tokens=len(expected_ids), ignore_eos=True)
            req = Request(f"http://127.0.0.1:{args.http_port}/v1/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=120) as stream:
                response = json.load(stream)
            actual = response["choices"][0]["text"]
            assert actual == tokenizer.decode(expected_ids, skip_special_tokens=True), (actual, expected_ids)
            assert response["usage"]["completion_tokens"] == len(expected_ids)
            report["http_text"] = actual
        finally:
            subprocess.run(command + ["stop", "--run", str(run)], check=True)
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
