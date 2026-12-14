"""Unit tests for controlled tracks (synthetic inputs and the Python reference only)."""

from __future__ import annotations

import csv
import itertools
import json

import numpy as np
import pytest

from corsika8_validation import frank_tamm as ft
from corsika8_validation import tracks as tr
from corsika8_validation.cerenk_ref import ReferenceConfig, emit_segments
from corsika8_validation.segments import Bunch, Segment

PROFILE = ft.IndexProfile(
    [0.0, 5000.0, 10000.0, 20000.0, 30000.0], [3e-4, 1.2e-4, 4.5e-5, 6e-6, 1e-6]
)


def _track(n_split: int, **kw):
    return tr.make_split_track(PROFILE, n_split=n_split, **kw)


def test_straight_segments_partition_the_path():
    segs = _track(10, total_m=0.5)
    assert len(segs) == 10
    assert sum(s.path_length for s in segs) == pytest.approx(0.5)
    for a, b in itertools.pairwise(segs):
        assert (a.x1, a.y1, a.z1) == pytest.approx((b.x0, b.y0, b.z0))
        assert a.t1 == pytest.approx(b.t0)
    assert all(s.flags & 4 for s in segs)
    assert all(s.e0 == s.e1 for s in segs)


def test_straight_segment_index_from_atmprof():
    segs = _track(1)
    s = segs[0]
    assert s.n0 == pytest.approx(PROFILE.n(s.z0))
    assert s.n1 == pytest.approx(PROFILE.n(s.z1))


def test_yield_tracks_span_threshold():
    segs, index = tr.make_yield_tracks(PROFILE, path_m=0.1)
    assert len(segs) == len(index) == 5 * 3 * 6
    below = [r for r in index if r["factor_threshold"] < 1.0]
    above = [r for r in index if r["factor_threshold"] > 1.0]
    assert below and above
    for r in index:
        assert r["E_threshold_gev"] > 0


def test_yield_metric_zero_error_for_reference_on_synthetic():
    segs = _track(1, total_m=0.2, energy_gev=100.0)
    bunches, _results = emit_segments(segs, ReferenceConfig())
    summary, details = tr.compare_yield(segs, bunches, 0.0)
    assert any(d["class"] == "away" for d in details)
    away = [
        r
        for r in summary
        if r["metric"] == "yield_rel_diff_max" and r["bin"]["class"] == "away"
    ]
    assert away and abs(away[0]["value"]) < 1e-6
    total = next(r for r in summary if r["metric"] == "yield_emitted_total")["value"]
    ft_total = next(r for r in summary if r["metric"] == "yield_ft_total")["value"]
    assert total == pytest.approx(ft_total, rel=1e-6)


def test_below_threshold_segment_is_classified():
    seg = tr.straight_segments(
        1, 1, "mu-", 0.2, (0, 0, 5000.0), (0, 0, -1.0), 0.1, 1, PROFILE
    )
    _summary, details = tr.compare_yield(seg, [], 0.0)
    assert details[0]["class"] == "below_threshold"


def test_split_invariance_of_yield_and_ring_radius():
    rows_input = {}
    for n in (1, 2, 10):
        segs = _track(n, total_m=0.5)
        bunches, _ = emit_segments(segs, ReferenceConfig())
        rows_input[n] = (segs, bunches, 0.0)
    rows = tr.compare_split_values(rows_input)
    for r in rows:
        if r["metric"] in ("yield_rel_change", "ring_radius_rel_change"):
            assert abs(r["value"]) < 1e-3


def test_ring_radius_of_a_known_straight_projection():
    # one bunch straight below the impact: radius equals the horizontal offset of its hit
    seg = Segment(
        1,
        1,
        0,
        13,
        -1,
        0.1,
        0.0,
        0.0,
        1000.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        20.0,
        20.0,
        0.0,
        0.0,
        1000.0,
        1.0,
        1.0,
        1.0,
        0,
    )
    b = Bunch(1, 1, 0, 1, 1.0, 3.0, 4.0, 500.0, 0.0, 0.0, 0.0, -1.0, 1.0)
    assert tr.ring_radius_m([seg], [b], 0.0) == pytest.approx(5.0)


def test_track_length_histograms_sum_to_one(tmp_path):
    segs = _track(4, total_m=0.5)
    weights = {s.key: 1.0 for s in segs}
    atm = tmp_path / "atm.dat"
    atm.write_text(
        "0.0 1.0 1000.0 3e-4\n5.0 0.7 500.0 1.2e-4\n10.0 0.4 200.0 4.5e-5\n"
        "20.0 0.1 50.0 6e-6\n30.0 0.01 1.0 1e-6\n"
    )
    rows = tr.track_length_hists("c8", segs, weights, atm)
    total = sum(r["fraction"] for r in rows if r["dimension"] == "particle")
    assert total == pytest.approx(1.0)


def test_filter_identity_detects_mismatch(tmp_path):
    d = tmp_path / "case-a"
    d.mkdir()
    rows = [["1", "2", "3.5"], ["4", "5", "6.0"]]
    for name, data in (("hits-filter-on.csv", rows), ("hits-filter-off.csv", rows)):
        with (d / name).open("w", newline="") as fh:
            csv.writer(fh).writerows(data)
    out = tmp_path / "m.json"
    assert tr.main(["filter-identity", "--root", str(tmp_path), "--out", str(out)]) == 0
    mism = [
        r
        for r in json.loads(out.read_text())
        if r["metric"] == "filter_identity_mismatch"
    ]
    assert mism[0]["value"] == 0.0
    with (d / "hits-filter-off.csv").open("a", newline="") as fh:
        csv.writer(fh).writerow(["7", "8", "9"])
    assert tr.main(["filter-identity", "--root", str(tmp_path), "--out", str(out)]) == 0
    mism = [
        r
        for r in json.loads(out.read_text())
        if r["metric"] == "filter_identity_mismatch"
    ]
    assert mism[0]["value"] == 1.0


def test_filter_identity_blocked_without_inputs(tmp_path):
    assert (
        tr.main(
            [
                "filter-identity",
                "--root",
                str(tmp_path / "missing"),
                "--out",
                str(tmp_path / "m.json"),
            ]
        )
        == 3
    )


def test_light_csv_reader_accepts_aliases(tmp_path):
    path = tmp_path / "light.csv"
    path.write_text(
        "shower,tel_id,photons,t_ns\n0,1,2.0,10.0\n0,1,3.0,12.0\n0,2,1.0,5.0\n"
    )
    data = tr.read_light_csv(path)
    assert sorted(data) == [1, 2]
    assert data[1]["w"].tolist() == [2.0, 3.0]


def test_light_csv_reader_rejects_missing_columns(tmp_path):
    path = tmp_path / "light.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        tr.read_light_csv(path)


def test_replay_stats_identical_light_gives_unit_ratio_and_zero_dt():
    rng = np.random.default_rng(1)
    w = rng.uniform(1, 5, 200)
    t = rng.normal(100.0, 2.0, 200)
    c7 = {0: {"w": w, "t": t}}
    c8 = {0: {"w": w.copy(), "t": t.copy()}}
    rows = tr.replay_telescope_stats(c7, c8, {0: 12.5}, n_boot=50)
    ratio = next(r for r in rows if r["metric"] == "density_ratio")
    dt = next(r for r in rows if r["metric"] == "t_mean_diff_ns")
    assert ratio["value"] == pytest.approx(1.0)
    assert dt["value"] == pytest.approx(0.0, abs=1e-12)
    assert ratio["lo"] <= 1.0 <= ratio["hi"]


def test_split_cli_writes_tables(tmp_path):
    atm = tmp_path / "atm.dat"
    atm.write_text(
        "0.0 1.0 1000.0 3e-4\n5.0 0.7 500.0 1.2e-4\n10.0 0.4 200.0 4.5e-5\n20.0 0.1 50.0 6e-6\n30.0 0.01 1.0 1e-6\n"
    )
    assert (
        tr.main(
            [
                "split",
                "--atmprof",
                str(atm),
                "--out",
                str(tmp_path / "out"),
                "--splits",
                "1",
                "3",
            ]
        )
        == 0
    )
    assert (tmp_path / "out" / "split-3.csv").exists()
    assert (tmp_path / "out" / "split-3.meta.json").exists()


def test_missing_atmprof_is_blocked(tmp_path):
    assert (
        tr.main(
            ["synth", "--atmprof", str(tmp_path / "none.dat"), "--out", str(tmp_path)]
        )
        == 3
    )
