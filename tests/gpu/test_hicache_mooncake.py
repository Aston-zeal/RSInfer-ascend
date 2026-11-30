"""The hierarchical prefix cache with a real Mooncake Store (doc/specs/2026-11-27-hicache.md): engines
started as an operator starts them (``deploy/rsinfer.py serve``, a small random-weight Qwen3.8, fp32)
share one ``mooncake_master`` this test starts, on the CPU and on the GPU.

- An engine that never computed a prompt takes its prefix from what another engine published, and
  generates what an engine without the cache generates.
- Pages are stored once however many checkpoints and engines publish them: the master is never asked
  to store an object that is there (its ``*object_already_exists*`` counters stay 0).
- Pages the store lost (removed here, as an eviction would) make the checkpoint a miss: the engine
  computes the prompt, generates the same, puts the pages back, and a third engine reads it whole.
  The engines and the master keep serving throughout.

Manual (``tests/gpu`` is not collected by default): the ``mooncake`` package and its
``mooncake_master`` next to the Python running the tests (or on ``PATH``); the GPU case needs a GPU.
Each engine takes 12% of the GPU's memory.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from tests.scenarios.deploy import cli, free_port, post, served
from tests.units.support.tokenizer import save_tokenizer
from tests.units.support.worker import tiny_config

VOCAB = 300
PREFIX = " ".join(f"w{(7 * i) % 290 + 5}" for i in range(140))
"""Shared by every prompt: past two checkpoints of the grid (64 tokens) at a token budget of 64."""
PROMPTS = {"a": PREFIX + " w1 w2 w3", "a2": PREFIX + " w9 w9", "b": PREFIX + " w4 w5", "e": PREFIX + " w6 w7 w8"}


def master_binary() -> str:
    here = Path(sys.executable).with_name("mooncake_master")
    found = str(here) if here.exists() else shutil.which("mooncake_master")
    assert found, "mooncake_master is neither next to this Python nor on PATH (pip install mooncake-transfer-engine)"
    return found


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tokenizer(tmp_path_factory.mktemp("tokenizer"), VOCAB, eos_in_config=False)


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("hicache")
    src = root / "config"
    src.mkdir()
    text = {**tiny_config(vocab_size=VOCAB).to_dict(), "model_type": "qwen3_5_text"}
    src.joinpath("config.json").write_text(json.dumps(
        {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "eos_token_id": 0,
         "text_config": text}))
    cli("checkpoint", "--config", str(src), "--out", str(root / "ckpt"), "--dtype", "f32", "--device", "cpu",
        "--seed", "5")
    return root / "ckpt"


class Master:
    def __init__(self, rpc: int, metrics: int) -> None:
        self.address, self.metrics_port = f"127.0.0.1:{rpc}", metrics

    def metrics(self) -> dict[str, float]:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.metrics_port}/metrics", timeout=10) as r:
            lines = r.read().decode().splitlines()
        return {k: float(v) for k, _, v in (line.partition(" ") for line in lines if line and not line.startswith("#"))
                if "{" not in k}


@pytest.fixture
def master(tmp_path: Path) -> Generator[Master]:
    rpc, metrics = free_port(), free_port()
    log = open(tmp_path / "master.log", "wb")  # noqa: SIM115 - the child writes to it
    proc = subprocess.Popen([master_binary(), f"--rpc_port={rpc}", f"--metrics_port={metrics}"], stdout=log,
                            stderr=log, start_new_session=True)
    try:
        deadline = time.monotonic() + 30
        while True:
            assert proc.poll() is None, (tmp_path / "master.log").read_text()
            try:
                socket.create_connection(("127.0.0.1", rpc), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "mooncake_master did not come up"
                time.sleep(0.3)
        yield Master(rpc, metrics)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(30)


def args(model: Path, tokenizer: Path, device: str, *more: str) -> list[str]:
    return ["--model", str(model), "--tokenizer", str(tokenizer), "--device", device, "--dtype", "f32", "--conv-dtype",
            "f32", "--page-size", "4", "--max-rows", "8", "--max-context", "256", "--token-budget", "64",
            "--cpu-bytes", str(16 << 20), "--mem-fraction", "0.12", "--timeout", "300", *more]


def tiered(master: Master) -> list[str]:
    """The cache's tiers, the store reached on this machine (other clients read an engine's segment there)."""
    return ["--hicache-size", "0.0625", "--hicache-storage-backend", "mooncake", "--hicache-mooncake-master",
            master.address, "--set", "hicache.mooncake_local_hostname=127.0.0.1",
            "--set", f"hicache.mooncake_segment_bytes={64 << 20}", "--set", f"hicache.mooncake_buffer_bytes={16 << 20}",
            "--set", "hicache.min_restore_tokens=16"]


def complete(url: str, prompt: str) -> str:
    got: dict[str, Any] = post(url + "/v1/completions", {"model": "Qwen3.8-27B", "prompt": prompt, "max_tokens": 12,
                                                         "temperature": 0.0})
    return str(got["choices"][0]["text"])


def settle(master: Master, seconds: float = 3.0) -> dict[str, float]:
    """Let the publishes of what just ran finish: the master's key count stops changing."""
    last, since = master.metrics()["master_key_count"], time.monotonic()
    deadline = time.monotonic() + 60
    while time.monotonic() - since < seconds:
        assert time.monotonic() < deadline, "the store did not settle"
        time.sleep(0.5)
        now = master.metrics()["master_key_count"]
        if now != last:
            last, since = now, time.monotonic()
    return master.metrics()


def store_client(master: Master) -> Any:
    store: Any = importlib.import_module("mooncake.store").MooncakeDistributedStore()
    assert store.setup("127.0.0.1", "P2PHANDSHAKE", 16 << 20, 16 << 20, "tcp", "", master.address) == 0
    return store


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_engines_share_prefixes_through_mooncake_and_generate_what_one_without_the_cache_does(
        model: Path, tokenizer: Path, master: Master, tmp_path: Path, device: str) -> None:
    with served(tmp_path / "plain", *args(model, tokenizer, device), ready_s=300) as url:
        want = {name: complete(url, p) for name, p in PROMPTS.items()}
    assert len({*want.values()}) > 1, want  # the tails matter: a hit cannot pass for a miss

    client = store_client(master)  # keeps a small segment of its own for the whole test
    try:
        with served(tmp_path / "a", *args(model, tokenizer, device, *tiered(master)), ready_s=300) as a:
            assert complete(a, PROMPTS["a"]) == want["a"]
            first = settle(master)
            assert first["master_key_count"] > 0
            assert complete(a, PROMPTS["a2"]) == want["a2"]  # same prefix: its pages are not stored again
            m = settle(master)
            assert m["master_put_start_object_already_exists_total"] == 0
            assert m["master_batch_put_start_object_already_exists_total"] == 0

            with served(tmp_path / "b", *args(model, tokenizer, device, *tiered(master)), ready_s=300) as b:
                reads = m["master_batch_get_replica_list_items_total"]
                assert complete(b, PROMPTS["b"]) == want["b"]  # never computed here: the prefix came from the store
                m = settle(master)
                assert m["master_batch_get_replica_list_items_total"] > reads
                assert m["master_batch_put_start_object_already_exists_total"] == 0

            # The pages go (as an eviction would take them); the checkpoints' metadata stays.
            assert client.remove_by_regex(".*:kv:.*", True) > 0
            with served(tmp_path / "e1", *args(model, tokenizer, device, *tiered(master)),
                        ready_s=300) as e1:
                assert complete(e1, PROMPTS["e"]) == want["e"]  # a miss: it computes, and puts the pages back
                settle(master)
            assert complete(a, PROMPTS["a"]) == want["a"]  # the other engine serves on
            with served(tmp_path / "e2", *args(model, tokenizer, device, *tiered(master)),
                        ready_s=300) as e2:
                reads = master.metrics()["master_batch_get_replica_list_items_total"]
                assert complete(e2, PROMPTS["e"]) == want["e"]
                assert master.metrics()["master_batch_get_replica_list_items_total"] > reads
    finally:
        client.close()
