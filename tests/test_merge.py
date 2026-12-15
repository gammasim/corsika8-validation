import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from corsika8_validation.merge import MergeError, merge_case


def write_block(
    raw,
    case_id,
    code,
    block,
    seed,
    shower_ids,
    *,
    status="done",
    cpu=2.0,
    wall=3.0,
    summary=True,
):
    bd = raw / "rev1" / case_id / code / f"block-{block:03d}"
    bd.mkdir(parents=True)
    (bd / "provenance.json").write_text(
        json.dumps(
            {
                "status": status,
                "code": code,
                "block": block,
                "seed": seed,
                "case_id": case_id,
                "cpu_s": cpu,
                "wall_s": wall,
            }
        )
    )
    if summary:
        pq.write_table(
            pa.table(
                {
                    "code": [code] * 2,
                    "case_id": [case_id] * 2,
                    "block": [block] * 2,
                    "shower_id": [shower_ids[0]] * 2,
                    "reuse_id": [0, 0],
                    "photons": pa.array([5, 6], pa.int64()),
                }
            ),
            bd / "summary.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "code": [code] * len(shower_ids),
                    "case_id": [case_id] * len(shower_ids),
                    "block": [block] * len(shower_ids),
                    "shower_id": pa.array(shower_ids, pa.int64()),
                    "nmax": [1.0] * len(shower_ids),
                }
            ),
            bd / "showers.parquet",
        )
    return bd


def test_merge_two_blocks(tmp_path):
    raw = tmp_path / "raw"
    write_block(raw, "c.a", "c7", 0, 11, [0, 1])
    write_block(raw, "c.a", "c7", 1, 12, [2, 3])
    write_block(raw, "c.a", "c8", 0, 11, [0, 1])
    out = tmp_path / "out"
    rep = merge_case("c.a", raw, "rev1", out, block_size=2, expected_blocks=2)
    assert rep["codes"]["c7"]["blocks_used"] == [0, 1]
    assert rep["codes"]["c7"]["showers"] == 4
    assert rep["codes"]["c7"]["cpu_s"] == 4.0
    assert rep["codes"]["c8"]["blocks_missing"] == [1]
    assert rep["total"]["showers"] == 6
    sh = pq.read_table(out / "showers.parquet")
    assert sh.num_rows == 6
    assert (
        pq.read_table(out / "summary.parquet").num_rows == 6
    )  # 2 rows per block, 3 blocks
    saved = json.loads((out / "merge.json").read_text())
    assert saved["codes"]["c7"]["seeds"] == {"0": 11, "1": 12}


def test_duplicate_shower_id_rejected(tmp_path):
    raw = tmp_path / "raw"
    write_block(raw, "c.a", "c7", 0, 11, [0, 1])
    write_block(raw, "c.a", "c7", 1, 12, [1, 2])  # shower 1 again
    with pytest.raises(MergeError, match="duplicate shower id 1"):
        merge_case("c.a", raw, "rev1", tmp_path / "out")


def test_shower_id_outside_block_rejected(tmp_path):
    raw = tmp_path / "raw"
    write_block(raw, "c.a", "c7", 0, 11, [0, 5])
    with pytest.raises(MergeError, match="outside block"):
        merge_case("c.a", raw, "rev1", tmp_path / "out", block_size=2)


def test_duplicate_seed_rejected(tmp_path):
    raw = tmp_path / "raw"
    write_block(raw, "c.a", "c8", 0, 7, [0, 1])
    write_block(raw, "c.a", "c8", 1, 7, [2, 3])
    with pytest.raises(MergeError, match="seed 7"):
        merge_case("c.a", raw, "rev1", tmp_path / "out")


def test_missing_and_incomplete_blocks_reported(tmp_path):
    raw = tmp_path / "raw"
    write_block(raw, "c.a", "c7", 0, 11, [0, 1])
    write_block(raw, "c.a", "c7", 1, 12, [2, 3], status="failed")
    rep = merge_case("c.a", raw, "rev1", tmp_path / "out", expected_blocks=3)
    c = rep["codes"]["c7"]
    assert c["blocks_used"] == [0]
    assert c["blocks_missing"] == [1, 2]
    assert c["blocks_incomplete"] == {"1": "status failed"}
