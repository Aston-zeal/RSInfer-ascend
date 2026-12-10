"""Specialize CANNBot's direct-invoke Torch target for the audited P71 decode shape."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(round_dir, counters, cannbot, output):
    report = json.loads((round_dir / "result.json").read_bytes())
    if (report["status"] != "cpu_numerics_passed" or report["strategy"] !=
            "ascendc-evolution-strategies#card/P71_matmul_ibshare_l1" or
            report["counters_sha256"] != sha(counters)):
        raise ValueError("expected a qualified CPU P71 round and its original counters")
    ranks = json.loads(counters.read_bytes())
    shape = "14,2560;64,2560,1280;64,640,2560;14,10;64,1280;64,2560;14,10;14"
    if not ranks or any({s.strip('"') for s in rank["shape_counts"]} != {shape} for rank in ranks.values()):
        raise ValueError("unsupported W8A8 capture shape")
    card = cannbot / "community/ops/ascendc-evolution-strategies/references/preconditions/P71.yaml"
    template = cannbot / "ops/torch-ascendc-op-extension/templates/direct-invoke/CMakeLists_template.cmake"
    if "P71_matmul_ibshare_l1" not in card.read_text(encoding="utf-8"):
        raise ValueError("unexpected CANNBot strategy card")
    cmake = template.read_text(encoding="utf-8")
    cmake = cmake[:cmake.index("add_executable(")] + cmake[cmake.index("find_package(Python3"):]
    cmake = cmake.replace("<operator_name>", "p71").replace("    op_extension/register.cpp", "")
    cmake = cmake.replace("    torch_npu\n", "    torch_npu\n    ${TORCH_LIBRARIES}\n")
    cmake = cmake.replace("    ${TORCH_INCLUDE_DIRS}", "    ${Python3_INCLUDE_DIRS}\n    ${TORCH_INCLUDE_DIRS}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "project"
        stage.mkdir()
        (stage / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
        for src, dest in [("kernel.asc.in", "op_kernel/p71_kernel.asc"),
                          ("binding.cpp.in", "op_extension/p71_torch.cpp")]:
            path = stage / dest
            path.parent.mkdir()
            source = Path(__file__).with_name(src).read_text(encoding="utf-8-sig")
            path.write_text(source.replace("@WIDTH@", "2560").replace("@INNER@", "640"), encoding="utf-8")
        files = {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob("*") if p.is_file()}
        manifest: dict[str, object] = {"schema": 1, "strategy": "P71", "arch": "dav-2201", "status": "source_generated",
                    "cpu_round_sha256": sha(round_dir / "result.json"), "counters_sha256": sha(counters),
                    "cannbot_template_sha256": sha(template), "strategy_card_sha256": sha(card),
                    "torch_op": "rsinfer_ascend::p71_gate_up", "files": files}
        if "knowledge" in report:
            manifest["knowledge_sources"] = [{key: card[key] for key in ("id", "url", "blob")}
                                             for card in report["knowledge"]]
        (stage / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("round-dir", "counters", "cannbot", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    generate(**vars(parser.parse_args()))
