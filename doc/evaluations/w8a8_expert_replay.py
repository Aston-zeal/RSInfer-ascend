"""Submit a local RSInfer decode step for an InferRSI W8A8 fixture."""

import argparse
import hashlib
import json
from time import perf_counter
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from core.common.ids import ProcId
from core.common.manifest import load_manifest
from core.context.config import config_entries
from core.contracts.columns import Column
from core.contracts.model import WeightDecl
from core.contracts.records import (STEP_PLAN, STEP_RESULT, AddedRow, BatchPlan, Resync, RowDelta,
                                    Sampled, StateOps, StepFailure, StepStats)
from core.ipc.records import RecordBuilder, decode_record, encode_record, read_sections
from platforms.torch_eager import TorchEagerPlatform
from unit.runtime import ProcessPlan, ReloadPlan, UnitRuntime, UnitSpec


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENGINE = REPO / "engine"
UNITS = REPO / "deploy/packages/kernels-w8a8/units"


class LocalStreams:
    """Scheduler-side plan and result records at the worker's normal stream boundary."""

    generation = 1

    def __init__(self, plan):
        self.plans = deque([plan])
        self.results = []

    def reader(self, name, host):
        if name != "plans":
            raise ValueError(name)
        return self

    def writer(self, proc, name):
        if name != "results.0":
            raise ValueError(name)
        return self

    def read(self, timeout=None):
        return self.plans.popleft() if self.plans else None

    def write(self, data, timeout=None):
        self.results.append(decode_record(data))
        return True


class ObservedGreedySampler:
    """Record the actual last-token logits consumed by the executor."""

    def sample(self, logits, sampling, positions):
        self.outputs = logits.detach().cpu().tolist()
        return logits.argmax(dim=-1)


def step_record(size, epoch=1):
    rows = range(size)
    plan = BatchPlan(Column.of("i32", rows), Column.of("i32", [1] * size),
                     Column.of("i32", [0] * size), Column.of("i64", rows),
                     Column.of("u8", [0] * size), "decode", 0)
    record = RecordBuilder(STEP_PLAN, epoch, 0)
    for section in (RowDelta(added=[AddedRow(i, i) for i in rows], full=True), plan, StateOps()):
        record.add(section.SECTION, section)
    return encode_record(record.build())


def fixture_inputs(case, checkpoint, device='cpu'):
    experts = case["experts"]
    weights, declarations = {}, []
    for key in ("gate", "up", "down", "gate_scales", "up_scales", "down_scales"):
        scale = key.endswith("_scales")
        t = torch.tensor([expert[key] for expert in experts], dtype=torch.float32 if scale else torch.int8)
        name = "expert." + key
        declarations.append(WeightDecl(name, tuple(t.shape), format="f32" if scale else "i8"))
        weights[name] = t
    save_file(weights, str(checkpoint))
    tokens = torch.tensor(case["tokens"], dtype=torch.int8)
    routes = case["routes"]
    if len(routes) != len(tokens):
        raise ValueError("expected one routing list per input row")
    ids = torch.full((len(tokens), max(map(len, routes))), -1, dtype=torch.long)
    probs = torch.zeros(ids.shape, dtype=torch.float32)
    for row, assignments in enumerate(routes):
        for slot, (expert, probability) in enumerate(assignments):
            ids[row, slot], probs[row, slot] = expert, probability
    return SimpleNamespace(tokens=tokens.to(device), scales=torch.tensor(case["token_scales"], dtype=torch.float32, device=device),
                           ids=ids.to(device), probs=probs.to(device), active=torch.tensor(case["active"], dtype=torch.bool, device=device),
                           declarations=declarations)


def manifest(directory):
    return load_manifest(directory / "unit.toml").unwrap()


@torch.inference_mode()
def replay(case, backend, units_root=UNITS, expected_solution=None, p71_library=None, *,
           inputs=fixture_inputs, model_unit=HERE / "w8a8_fixture", cpu_p71=False, native_npu=False, live_cycle=False, timing_steps=0, packed_trial=False):
    size = len(case["tokens"])
    proc = ProcId("local", "worker", 0)
    if p71_library or native_npu:
        from platforms.ascend_eager import AscendEagerPlatform
        platform = AscendEagerPlatform()
    else:
        platform = TorchEagerPlatform()
    runtime = UnitRuntime(proc, platform=platform)
    streams = LocalStreams(step_record(size))
    sampler = ObservedGreedySampler()
    units = [manifest(ENGINE / p) for p in ("core/kernels", "core/state/weights", "worker/batch",
                                              "core/plan", "executors/pytorch", "core/worker")]
    units += [manifest(units_root / "kernels/w8a8"), manifest(model_unit)]
    owners = units + [manifest(ENGINE / p) for p in ("core/state/holder", "core/state/alloc")]
    canonical = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "expert.safetensors"
        runtime.provide_host("replay.inputs@1", inputs(case, checkpoint, "npu:0" if p71_library or native_npu else "cpu"))
        runtime.provide_host("proc.streams@1", streams)
        runtime.provide_host("proc.control@1", SimpleNamespace(identity=digest))
        runtime.provide_host("layers.sampler@1", sampler)
        config = config_entries(units, owners, {
            "worker.scheduler": {"host": "local", "role": "scheduler", "index": 0},
            "weights.path": str(checkpoint), "batch.max_rows": size, "batch.max_context_len": 1,
            "plan.cuda_graph": "off", "w8a8.offload_gemm": backend == "npu" and not (p71_library or native_npu),
            **({"w8a8.cpu_p71_replay": True} if cpu_p71 else {}),
            **({"w8a8.p71_mode": "baseline"} if live_cycle else {}),
            "w8a8.p71_library": str(p71_library.resolve(strict=True)) if p71_library else "",
        })
        plan = ProcessPlan(proc, digest, [UnitSpec(unit) for unit in units], config, str(units_root.resolve()))
        try:
            runtime.load_process_plan(plan).unwrap()
            loop = runtime.lookup("proc.loop@1")

            def run_step(step, requested):
                with runtime.lookup("kernels.catalog@1").recording() as used:
                    start = perf_counter()
                    loop.step()
                    epoch = loop.quiesce()
                    elapsed = (perf_counter() - start) * 1000
                results = [r for r in streams.results if (r.schema, r.rank, r.epoch) == (STEP_RESULT, 0, step)]
                if epoch != step or len(results) != 1:
                    raise RuntimeError("worker failed to complete the expert decode step")
                for error in (StepFailure, Resync):
                    if error.SECTION in results[0].sections:
                        failure = read_sections(results[0], {error.SECTION: error}).unwrap()[error.SECTION]
                        raise RuntimeError(f"worker step {epoch}: {failure.reason}")
                sections = read_sections(results[0], {Sampled.SECTION: Sampled, StepStats.SECTION: StepStats}).unwrap()
                sampled = sections[Sampled.SECTION]
                expected = [max(range(len(row)), key=row.__getitem__) for row in sampler.outputs]
                if (list(sampled.rows.values()) != list(range(size)) or list(sampled.counts.values()) != [1] * size
                        or list(sampled.tokens.values()) != expected or sections[StepStats.SECTION].step != epoch):
                    raise RuntimeError("worker result did not match the observed decode step")
                default_solution = ("ascend" if backend == "npu" else "reference") + ".w8a8_experts"
                solution = requested or ("ascend.p71_gate_up" if p71_library else default_solution)
                if used != {solution}:
                    raise RuntimeError(f"expected {solution}, worker ran {used}")
                return {**({"step_elapsed_ms": elapsed} if timing_steps else {}), "input_sha256": digest, "gemm_backend": "npu" if p71_library or native_npu else backend, "outputs": sampler.outputs,
                        "tokens_per_expert": runtime.lookup("model@1").counts,
                        **getattr(runtime.lookup("model@1"), "evidence", {}),
                        "worker": {"epoch": epoch, "phase": "decode", "solution": solution,
                                   "sampled_tokens": list(sampled.tokens.values())}}

            if not live_cycle:
                return run_step(1, expected_solution)
            baseline = "ascend.native_experts" if native_npu else "reference.w8a8_experts"
            candidate = "ascend.p71_gate_up" if native_npu else "cpu.p71_tiles"
            epoch = 1
            def measure(result, solution):
                nonlocal epoch
                samples = []
                if timing_steps:
                    for i in range(timing_steps + 3):
                        epoch += 1
                        streams.plans.append(step_record(size, epoch))
                        measured = run_step(epoch, solution)
                        if i >= 3:
                            samples.append(measured["step_elapsed_ms"])
                    result["replay_step_ms"] = samples
                return result

            arms = {"baseline": measure(run_step(epoch, baseline), baseline)}
            reload = ReloadPlan(units_to_reload=[next(u for u in plan.units if u.id == "kernels.w8a8")])
            from experiment_flags import desired_mode
            flags = Path(directory)
            for filename, arm, solution in (
                    ("p71.enabled", "candidate", candidate), ("p71.enabled", "restored", baseline),
                    ("jump_moe.enabled", "skip", "diagnostic.skip_routed"),
                    ("jump_moe.enabled", "after_skip", baseline),
                    *([("packed.enabled", "packed", "ascend.packed_gate_up"),
                       ("packed.enabled", "after_packed", baseline),
                       ("grouped.enabled", "grouped", "ascend.grouped_routes"),
                       ("grouped.enabled", "after_grouped", baseline),
                       ("gmm.enabled", "gmm", "ascend.grouped_matmul"),
                       ("gmm.enabled", "after_gmm", baseline),
                       ("planned.enabled", "planned", "ascend.planned_gmm"),
                       ("planned.enabled", "after_planned", baseline)] if packed_trial else [])):
                marker = flags / filename
                if arm in ("candidate", "skip", "packed", "grouped", "gmm", "planned"):
                    marker.touch()
                else:
                    marker.unlink()
                mode = desired_mode(flags)
                start = perf_counter()
                change = runtime.reload(reload, values={"w8a8.p71_mode": mode}).unwrap()
                elapsed = (perf_counter() - start) * 1000
                if change.loaded != ["kernels.w8a8"] or change.unloaded != ["kernels.w8a8"]:
                    raise RuntimeError(f"unexpected reload scope: {change}")
                epoch += 1
                streams.plans.append(step_record(size, epoch))
                arms[arm] = measure(run_step(epoch, solution), solution)
                arms[arm]["local_reload_ms"] = elapsed
            return arms
        finally:
            runtime.unload_all().unwrap()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--gemm-backend", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--units-root", type=Path, default=UNITS)
    parser.add_argument("--expect-solution")
    parser.add_argument("--p71-library", type=Path, help="run a native NPU worker with the compiled P71 library")
    args = parser.parse_args()
    result = replay(json.loads(args.fixture.read_bytes()), args.gemm_backend, args.units_root, args.expect_solution, args.p71_library)
    args.result.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
