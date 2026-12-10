"""Indexed checkpoint selection at the same reader boundary used by load and refit."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from core.state.weights.unit import checkpoint_shards, safetensors_files, safetensors_weights_iterator


def index(root: Path, mapping: dict[str, str]) -> None:
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def test_read_only_owned_index_entries(tmp_path: Path) -> None:
    matrix = torch.arange(12).reshape(4, 3)
    save_file({"owned": matrix, "unlisted": torch.ones(1)}, str(tmp_path / "local.safetensors"))
    (tmp_path / "remote.safetensors").write_bytes(b"must not open this shard")
    (tmp_path / "stale.safetensors").write_bytes(b"outside the index")
    index(tmp_path, {"owned": "local.safetensors", "other": "remote.safetensors"})
    got = dict(safetensors_weights_iterator(str(tmp_path), lambda key: key != "other", lambda _: (1, 3)))
    assert list(got) == ["owned"]
    torch.testing.assert_close(got["owned"], matrix[1:3])


def test_misassigned_and_missing_shards_fail(tmp_path: Path) -> None:
    save_file({"other": torch.ones(1)}, str(tmp_path / "model.safetensors"))
    index(tmp_path, {"needed": "model.safetensors"})
    with pytest.raises(ValueError, match="indexed weights missing"):
        list(safetensors_weights_iterator(str(tmp_path)))
    index(tmp_path, {"needed": "missing.safetensors"})
    with pytest.raises(FileNotFoundError, match="missing shard"):
        checkpoint_shards(str(tmp_path))


@pytest.mark.parametrize("filename", ["../outside.safetensors", "/outside.safetensors", "C:/outside.safetensors"])
def test_index_paths_stay_relative(tmp_path: Path, filename: str) -> None:
    index(tmp_path, {"needed": filename})
    with pytest.raises(ValueError, match="invalid tensor or shard path"):
        checkpoint_shards(str(tmp_path))

def test_existing_shard_list_callers(tmp_path: Path) -> None:
    save_file({"local": torch.ones(1)}, str(tmp_path / "model.safetensors"))
    files = safetensors_files(str(tmp_path))
    assert files == [str(tmp_path / "model.safetensors")]
    assert list(dict(safetensors_weights_iterator(hf_weights_files=files))) == ["local"]
