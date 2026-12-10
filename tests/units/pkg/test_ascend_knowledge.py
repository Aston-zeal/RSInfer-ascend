"""The offline catalog is queryable without the profiling toolchain."""
import hashlib
import subprocess

import pytest

from doc.evaluations.ascend_knowledge import entries, read_source, search


def test_catalog_routing():
    cards = list(entries())
    assert len(cards) == len({card["id"] for card in cards})
    assert all(len(card["blob"]) == len(card["revision"]) == 40 for card in cards)
    assert search("专家矩阵乘")[0]["id"] == "grouped-matmul"
    assert {"ibshare", "grouped-matmul"} <= {c["id"] for c in search("mte2_stall")}
    assert search("MTP")[0]["id"] == "mtp"
    assert not search("unrelated")


def test_original_is_read_from_pinned_tree(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args]).decode().strip()

    git("init", "-q")
    page = tmp_path / "example.md"
    page.write_bytes(b"source")
    git("add", "example.md")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "source")
    card = {"revision": git("rev-parse", "HEAD"), "path": page.name,
            "blob": hashlib.sha1(b"blob 6\0source").hexdigest()}
    page.write_bytes(b"modified")
    assert read_source(card, tmp_path) == b"source"
    with pytest.raises(ValueError, match="differs"):
        read_source(dict(card, blob="0" * 40), tmp_path)
