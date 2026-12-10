"""Device-only tests; runnable without an accelerator or POSIX workspace locks."""
import sys

from deploy.pkg.env import TargetProfile, check_compat, merge_profile, probe_environment
from deploy.pkg.manifest import load_package
from deploy.pkg.resolver import resolve_packages


def test_ascend_host_probe_uses_registered_npu(monkeypatch):
    from types import SimpleNamespace
    from deploy.pkg.env import probe_environment, profile_matches_local_host

    backend = SimpleNamespace(is_available=lambda: True, get_device_name=lambda index: "Ascend910_9391")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=backend, cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=backend))
    target = probe_environment(detect_runtimes=False)
    assert (target.device, target.arch) == ("npu", "ascend910_9391")
    assert profile_matches_local_host(target)

def test_npu_manifest_and_device_switch(tmp_path):
    (tmp_path / "package.toml").write_text(
        '[package]\nname="npu-expert"\nversion="0.1.0"\ncategory="kernel"\n'
        '[compat]\ndevices=["npu"]\narchs=["Ascend910_9391"]\npython_packages=["torch_npu"]\n'
    )
    pkg = load_package(tmp_path)
    gpu = TargetProfile(device="cuda", arch="sm100", cuda_version="13", runtimes=frozenset({"flashinfer"}))
    assert not check_compat(pkg, gpu).compatible
    npu = merge_profile(gpu, device="npu")
    assert not npu.cuda_version and not npu.arch and not npu.runtimes
    target = probe_environment(device="npu", arch="Ascend910_9391", detect_runtimes=False, with_runtimes=["torch_npu"])
    assert check_compat(pkg, target).compatible
    assert resolve_packages([pkg.name], {pkg.name: pkg}, target).packages == (pkg,)
    assert not resolve_packages([pkg.name], {pkg.name: pkg}, gpu).ok
