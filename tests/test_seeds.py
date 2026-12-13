import hashlib

import pytest

from corsika8_validation.seeds import block_seed, c7_seed_lines, n_blocks, shower_ids


def test_block_seed_matches_design_formula():
    digest = hashlib.sha256(b"legacy.g100-z20:3").hexdigest()
    expected = int(digest[:8], 16) % 800_000_000 + 1
    assert block_seed("legacy.g100-z20", "c7", 3) == expected


def test_block_seed_same_for_both_codes_and_range():
    s7 = block_seed("case.a", "c7", 0)
    s8 = block_seed("case.a", "c8", 0)
    assert s7 == s8
    assert 1 <= s7 <= 800_000_000


def test_block_seed_differs_per_block_and_case():
    seeds = {block_seed("case.a", "c8", b) for b in range(50)}
    assert len(seeds) == 50
    assert block_seed("case.a", "c8", 0) != block_seed("case.b", "c8", 0)


def test_block_seed_rejects_bad_input():
    with pytest.raises(ValueError):
        block_seed("case.a", "c9", 0)
    with pytest.raises(ValueError):
        block_seed("case.a", "c8", -1)


def test_c7_seed_lines():
    assert c7_seed_lines(12345) == [
        "SEED 1 12346 0",
        "SEED 2 12347 0",
        "SEED 3 12348 0",
        "SEED 4 12349 0",
    ]


def test_c7_seed_limit():
    c7_seed_lines(899_999_995)  # top stream seed 899999999 < 900000000
    with pytest.raises(ValueError):
        c7_seed_lines(899_999_996)


def test_shower_ids_and_blocks():
    assert list(shower_ids(0, 50))[:3] == [0, 1, 2]
    assert shower_ids(2, 50).start == 100
    assert shower_ids(2, 50).stop == 150
    assert n_blocks(1000, 50) == 20
    with pytest.raises(ValueError):
        n_blocks(1001, 50)
