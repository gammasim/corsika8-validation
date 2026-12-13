import json
import math

import pytest

from corsika8_validation.replay_compare import compare_files, compare_tables
from corsika8_validation.segments import (
    Bunch,
    read_emission_table,
    write_emission_table,
)

METRICS = [
    "substep_count_mismatches",
    "bunch_count_mismatches",
    "yield_rel_diff_total",
    "yield_rel_diff_max",
    "cos_cone_absdiff_max",
    "time_absdiff_max_ns",
    "sin2_absdiff_max_near_threshold",
]


def _bunch(segment=0, substep=1, photons=1.0, cos=0.9997, t=0.5, z=2999.9):
    sin = math.sqrt(1 - cos * cos)
    return Bunch(1, 1, segment, substep, photons, 0.0, 0.0, z, t, sin, 0.0, -cos, cos)


def _write(tmp_path, name, bunches, substeps):
    info = [
        {"event_id": 1, "track_id": 1, "segment": s, "substeps": n}
        for s, n in substeps.items()
    ]
    path = tmp_path / f"{name}.csv"
    write_emission_table(path, bunches, info)
    return path


def _values(metrics):
    return {m["metric"]: m["value"] for m in metrics}


def test_identical_tables_have_zero_metrics(tmp_path):
    bunches = [_bunch(substep=1), _bunch(substep=2, t=1.5)]
    a = _write(tmp_path, "a", bunches, {0: 3})
    b = _write(tmp_path, "b", bunches, {0: 3})
    metrics, summary = compare_tables(read_emission_table(a), read_emission_table(b))
    assert [m["metric"] for m in metrics] == METRICS
    values = _values(metrics)
    assert values["substep_count_mismatches"] == 0
    assert values["bunch_count_mismatches"] == 0
    assert values["yield_rel_diff_max"] == 0
    assert values["cos_cone_absdiff_max"] == 0
    assert values["time_absdiff_max_ns"] == 0
    assert values["sin2_absdiff_max_near_threshold"] == 0
    assert summary.matched_bunches == 2


def test_entries_have_lo_equal_hi_equal_value(tmp_path):
    a = _write(tmp_path, "a", [_bunch()], {0: 1})
    b = _write(tmp_path, "b", [_bunch()], {0: 1})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    for m in metrics:
        assert m["bin"] == {}
        assert m["lo"] == m["value"] == m["hi"]


def test_relative_yield_difference(tmp_path):
    a = _write(
        tmp_path, "a", [_bunch(photons=1.0), _bunch(substep=2, photons=1.0)], {0: 2}
    )
    b = _write(
        tmp_path, "b", [_bunch(photons=1.01), _bunch(substep=2, photons=1.0)], {0: 2}
    )
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    assert _values(metrics)["yield_rel_diff_max"] == pytest.approx(0.01 / 2.0)


def test_cone_and_time_differences(tmp_path):
    a = _write(tmp_path, "a", [_bunch(cos=0.9997, t=0.5)], {0: 1})
    b = _write(tmp_path, "b", [_bunch(cos=0.9997 + 2e-6, t=0.5 + 3e-7)], {0: 1})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    values = _values(metrics)
    assert values["cos_cone_absdiff_max"] == pytest.approx(2e-6)
    assert values["time_absdiff_max_ns"] == pytest.approx(3e-7)


def test_substep_count_mismatch_from_sidecar(tmp_path):
    bunches = [_bunch()]
    a = _write(tmp_path, "a", bunches, {0: 3})
    b = _write(tmp_path, "b", bunches, {0: 4})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    assert _values(metrics)["substep_count_mismatches"] == 1


def test_missing_bunch_is_a_bunch_mismatch(tmp_path):
    a = _write(tmp_path, "a", [_bunch(substep=1), _bunch(substep=2)], {0: 3})
    b = _write(tmp_path, "b", [_bunch(substep=1)], {0: 3})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    assert _values(metrics)["bunch_count_mismatches"] == 1


def test_bunch_at_different_substep_counts_as_mismatch(tmp_path):
    a = _write(tmp_path, "a", [_bunch(substep=1)], {0: 3})
    b = _write(tmp_path, "b", [_bunch(substep=2)], {0: 3})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    assert _values(metrics)["bunch_count_mismatches"] == 1


def test_near_threshold_sin2_only_uses_small_angles(tmp_path):
    # near threshold: cos close to 1 (sin2 ~ 6e-4); far: cos = 0.5 (sin2 = 0.75)
    a = _write(
        tmp_path,
        "a",
        [_bunch(substep=1, cos=0.9997), _bunch(substep=2, cos=0.5)],
        {0: 2},
    )
    b = _write(
        tmp_path,
        "b",
        [_bunch(substep=1, cos=0.9997 + 1e-6), _bunch(substep=2, cos=0.4)],
        {0: 2},
    )
    metrics, summary = compare_tables(read_emission_table(a), read_emission_table(b))
    values = _values(metrics)
    expected = abs((1 - (0.9997) ** 2) - (1 - (0.9997 + 1e-6) ** 2))
    assert values["sin2_absdiff_max_near_threshold"] == pytest.approx(
        expected, rel=1e-9
    )
    assert summary.near_threshold_bunches == 1
    # the far bunch dominates cos_cone but not the near-threshold sin2 metric
    assert values["cos_cone_absdiff_max"] == pytest.approx(0.1)


def test_no_near_threshold_bunch_gives_null(tmp_path):
    a = _write(tmp_path, "a", [_bunch(cos=0.5)], {0: 1})
    b = _write(tmp_path, "b", [_bunch(cos=0.5)], {0: 1})
    metrics, _ = compare_tables(read_emission_table(a), read_emission_table(b))
    assert _values(metrics)["sin2_absdiff_max_near_threshold"] is None


def test_compare_files_writes_metrics_json(tmp_path):
    a = _write(tmp_path, "a", [_bunch()], {0: 1})
    b = _write(tmp_path, "b", [_bunch(photons=1.5)], {0: 1})
    out = tmp_path / "metrics.json"
    _metrics, _summary = compare_files(a, b, out)
    data = json.loads(out.read_text())
    assert [d["metric"] for d in data] == METRICS
    assert data[2]["value"] == pytest.approx(0.5)
    assert data[2]["lo"] == data[2]["hi"] == data[2]["value"]
