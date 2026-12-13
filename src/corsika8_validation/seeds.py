"""Seeds and shower ids of seed blocks (design.md, "Seeds")."""

from __future__ import annotations

import hashlib

C7_SEED_LIMIT = 900_000_000  # C7 SEED lines must stay below this value
C7_SEED_STREAMS = 4  # SEED 1..4


def block_seed(case_id: str, code_family: str, block: int) -> int:
    """Base seed of a block, identical for C7 and C8.

    ``code_family`` is validated but is not part of the hash, so that both codes get
    the same base seed for the same block (the generators are independent anyway).
    """
    if code_family not in ("c7", "c8"):
        raise ValueError(f"unknown code family {code_family!r}")
    if block < 0:
        raise ValueError("block must be >= 0")
    digest = hashlib.sha256(f"{case_id}:{block}".encode()).hexdigest()
    return int(digest[:8], 16) % 800_000_000 + 1


def c7_seed_lines(seed: int) -> list[str]:
    """CORSIKA7 ``SEED k (seed + k) 0`` lines for k = 1..4."""
    top = seed + C7_SEED_STREAMS
    if top >= C7_SEED_LIMIT:
        raise ValueError(f"C7 seed {seed} gives stream seed {top} >= {C7_SEED_LIMIT}")
    return [f"SEED {k} {seed + k} 0" for k in range(1, C7_SEED_STREAMS + 1)]


def shower_ids(block: int, block_size: int) -> range:
    """Shower ids of a block: ``block * block_size + i``, i from 0."""
    if block < 0 or block_size <= 0:
        raise ValueError("block must be >= 0 and block_size > 0")
    start = block * block_size
    return range(start, start + block_size)


def n_blocks(showers: int, block_size: int) -> int:
    """Number of blocks; the total must be a whole number of blocks."""
    if block_size <= 0 or showers % block_size:
        raise ValueError(
            f"showers ({showers}) must be a multiple of block_size ({block_size})"
        )
    return showers // block_size
