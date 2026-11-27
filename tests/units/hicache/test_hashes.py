"""Chained page hashes (``core.contracts.cache``): how both ends of the host cache name pages and
checkpoints."""

from __future__ import annotations

from array import array

import pytest

from core.contracts.cache import HASH_BYTES, block_chain_hashes, checkpoint_key


def test_the_same_tokens_get_the_same_hashes_and_only_whole_pages_get_one() -> None:
    tokens = list(range(10))
    a = block_chain_hashes("ns", tokens, 4)
    assert a == block_chain_hashes("ns", tokens, 4) == block_chain_hashes("ns", memoryview(array("q", tokens)), 4)
    assert len(a) == 2 and all(len(h) == HASH_BYTES for h in a)  # 10 tokens: two pages of 4, the rest has none


def test_a_shared_prefix_shares_its_hashes_and_the_first_difference_changes_every_one_after() -> None:
    a = block_chain_hashes("ns", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4)
    b = block_chain_hashes("ns", [1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12], 4)
    assert a[0] == b[0] and a[1] != b[1] and a[2] != b[2]  # page 3's tokens are equal, its parent is not


def test_namespaces_and_page_sizes_never_share_a_hash() -> None:
    tokens = list(range(16))
    assert not set(block_chain_hashes("a", tokens, 4)) & set(block_chain_hashes("b", tokens, 4))
    assert not set(block_chain_hashes("ab", tokens, 4)) & set(block_chain_hashes("a", tokens, 4))
    assert block_chain_hashes("a", tokens, 4)[1] != block_chain_hashes("a", tokens, 8)[0]


def test_a_chain_continued_from_a_parent_equals_the_whole_chain() -> None:
    tokens = list(range(24))
    whole = block_chain_hashes("ns", tokens, 4)
    head = block_chain_hashes("ns", tokens[:8], 4)
    assert head + block_chain_hashes("ns", tokens[8:], 4, parent=head[-1]) == whole
    assert checkpoint_key(whole[-1]) == whole[-1].hex()


def test_a_bad_page_size_or_parent_is_refused() -> None:
    with pytest.raises(ValueError):
        block_chain_hashes("ns", [1, 2], 0)
    with pytest.raises(ValueError):
        block_chain_hashes("ns", [1, 2], 1, parent=b"short")
