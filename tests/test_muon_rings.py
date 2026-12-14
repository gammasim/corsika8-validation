"""Unit tests for muon impact-centred metrics (synthetic records only)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from corsika8_validation import muon_rings as mr


class FakeShower:
    """Minimal stand-in for readers.ShowerLight: one reuse with bunches per telescope."""

    def __init__(self, bunches):
        self.reuses = [type("R", (), {"bunches": bunches})()]


class FakeBunches:
    def __init__(self, x, y, photons):
        self.x_m = np.asarray(x, dtype=float)
        self.y_m = np.asarray(y, dtype=float)
        self.photons = np.asarray(photons, dtype=float)


class FakeTel:
    def __init__(self, x, y, r):
        self.x_m, self.y_m, self.r_m = x, y, r


def _record(impact, tels, light, edges):
    shower = FakeShower(light)
    return mr._shower_record(shower, impact, tels, edges)


def test_shower_record_bins_telescopes_by_distance_from_impact():
    tels = [FakeTel(10.0, 0.0, 5.0), FakeTel(100.0, 0.0, 5.0)]
    light = {
        0: FakeBunches([10.0], [0.0], [4.0]),
        1: FakeBunches([100.0], [0.0], [8.0]),
    }
    rec = _record((0.0, 0.0), tels, light, [0.0, 50.0, 200.0])
    assert rec["bins"][0, 0] == pytest.approx(4.0)
    assert rec["bins"][1, 0] == pytest.approx(8.0)
    assert rec["bins"][0, 1] == pytest.approx(math.pi * 25)


def test_ring_sums_use_hit_distance_from_impact():
    tels = [FakeTel(0.0, 30.0, 5.0)]
    light = {0: FakeBunches([3.0, 0.0], [34.0, 30.0], [1.0, 3.0])}
    rec = _record((0.0, 0.0), tels, light, [0.0, 100.0])
    d1, d2 = math.hypot(3, 34), 30.0
    w = 4.0
    assert rec["ring"][0] == pytest.approx(w)
    assert rec["ring"][1] == pytest.approx(1.0 * d1 + 3.0 * d2)
    assert rec["ring"][2] == pytest.approx(1.0 * d1**2 + 3.0 * d2**2)


def test_shower_without_impact_contributes_nothing():
    tels = [FakeTel(0.0, 0.0, 5.0)]
    rec = _record(None, tels, {0: FakeBunches([0.0], [0.0], [5.0])}, [0.0, 10.0])
    assert rec["photons"] == 0.0
    assert rec["bins"].sum() == 0.0


def _records(light_scale: float, n: int = 30, seed: int = 3):
    rng = np.random.default_rng(seed)
    tels = [FakeTel(0.0, float(y), 5.0) for y in (20.0, 60.0, 120.0)]
    out = {}
    for i in range(n):
        ix, iy = rng.normal(0, 3), rng.normal(60, 3)
        light = {}
        for k, t in enumerate(tels):
            m = 50
            x = np.full(m, t.x_m) + rng.normal(0, 2, m)
            y = np.full(m, t.y_m) + rng.normal(0, 2, m)
            light[k] = FakeBunches(x, y, np.full(m, 2.0 * (1 + 0.1 * k)) * light_scale)
        out[i] = _record((ix, iy), tels, light, [0.0, 40.0, 80.0, 160.0])
    return out


def test_identical_codes_give_unit_ratios():
    edges = [0.0, 40.0, 80.0, 160.0]
    recs = _records(1.0)
    metrics = mr.compute_metrics({"c7": recs, "c8": recs}, edges, n_boot=100, seed=1)
    ratios = [
        m
        for m in metrics
        if m["metric"] == "light_per_impact_bin_ratio" and m["value"] is not None
    ]
    assert ratios
    for m in ratios:
        assert m["value"] == pytest.approx(1.0)
        assert m["lo"] <= 1.0 <= m["hi"]
    rad = next(m for m in metrics if m["metric"] == "ring_radius_ratio")
    wid = next(m for m in metrics if m["metric"] == "ring_width_ratio")
    assert rad["value"] == pytest.approx(1.0)
    assert wid["value"] == pytest.approx(1.0)


def test_doubled_light_in_c8_doubles_bin_ratio_but_not_ring_radius():
    edges = [0.0, 40.0, 80.0, 160.0]
    r7 = _records(1.0)
    r8 = _records(2.0)
    metrics = mr.compute_metrics({"c7": r7, "c8": r8}, edges, n_boot=100, seed=1)
    for m in metrics:
        if m["metric"] == "light_per_impact_bin_ratio" and m["value"] is not None:
            assert m["value"] == pytest.approx(2.0)
    rad = next(m for m in metrics if m["metric"] == "ring_radius_ratio")
    assert rad["value"] == pytest.approx(1.0)


def test_compute_metrics_blocked_without_impacts():
    tels = [FakeTel(0.0, 0.0, 5.0)]
    empty = {0: _record(None, tels, {}, [0.0, 10.0])}
    with pytest.raises(mr.Blocked):
        mr.compute_metrics({"c7": empty, "c8": empty}, [0.0, 10.0], n_boot=10)


def test_cli_blocked_without_raw(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(
        '{"id": "shower.x", "primary": "mu-", "block_size": 5, '
        '"telescopes": {"x_m": [0], "y_m": [0], "z_m": 5.0, "radius_m": 5.0}}'
    )
    rc = mr.main(
        [
            "--case",
            str(case),
            "--revision",
            "r",
            "--out",
            str(tmp_path / "m.json"),
            "--raw",
            str(tmp_path),
        ]
    )
    assert rc == 3
