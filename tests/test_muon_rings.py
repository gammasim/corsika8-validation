"""Unit tests for muon impact-centred metrics (synthetic inputs only)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from corsika8_validation import muon_rings as mr
from corsika8_validation.readers import C_LIGHT_M_PER_NS, Telescope
from corsika8_validation.summary import c7_time_shift_ns

FINE = np.arange(0.0, 321.0, 2.0)
COARSE = [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0]


class FakeBunches:
    def __init__(self, x, y, photons):
        self.x_m = np.asarray(x, dtype=float)
        self.y_m = np.asarray(y, dtype=float)
        self.photons = np.asarray(photons, dtype=float)
        self.t_ns = np.zeros_like(self.x_m)
        self.plane_z_m = 0.0


class FakeReuse:
    def __init__(self, bunches, ox=0.0, oy=0.0):
        self.bunches = bunches
        self.offset_x_m = ox
        self.offset_y_m = oy


class FakeShower:
    def __init__(self, reuses):
        self.reuses = reuses


def _tels(points, r=5.0):
    return [Telescope(i, x, y, 0.0, r) for i, (x, y) in enumerate(points)]


def test_disk_overlap_limits():
    # disk fully inside the big disk: area of the small disk
    assert mr._disk_overlap(0.0, 5.0, 100.0) == pytest.approx(math.pi * 25)
    # disjoint
    assert mr._disk_overlap(50.0, 5.0, 10.0) == pytest.approx(0.0)
    # concentric, big disk inside small
    assert mr._disk_overlap(0.0, 5.0, 2.0) == pytest.approx(math.pi * 4)
    # half overlap of equal disks at distance r: known lens value
    r = 1.0
    d = 1.0
    expected = 2 * r * r * math.acos(d / (2 * r)) - 0.5 * d * math.sqrt(
        4 * r * r - d * d
    )
    assert mr._disk_overlap(d, r, r) == pytest.approx(expected)


def test_sampling_cumulative_counts_all_telescopes_once():
    # one telescope of radius 5 m centred on the impact: annulus areas sum to the disk area
    cum = mr.sampling_cumulative(
        np.array([0.0]), np.array([0.0]), np.array([5.0]), 0.0, 0.0, [0.0, 2.0, 10.0]
    )
    assert np.diff(cum)[0] == pytest.approx(math.pi * 4)
    assert np.diff(cum)[1] == pytest.approx(math.pi * (25 - 4))


def test_shower_record_bins_hits_by_their_own_distance():
    tels = _tels([(0.0, 30.0)])
    b = FakeBunches([3.0, 0.0], [34.0, 30.0], [1.0, 3.0])
    rec = mr._shower_record(
        FakeShower([FakeReuse({0: b})]), (0.0, 0.0), tels, [0.0, 20.0, 40.0]
    )
    d1, d2 = math.hypot(3, 34), 30.0  # 34.13 and 30
    assert rec["W"][0] == 0.0
    assert rec["W"][1] == pytest.approx(4.0)  # both hits at 30-34 m, bin [20, 40)
    assert rec["W"][0] + rec["W"][1] == pytest.approx(4.0)
    assert d1 < 40 and d2 < 40


def test_sampling_area_includes_telescopes_without_light():
    tels = _tels([(0.0, 30.0), (100.0, 0.0)])
    rec = mr._shower_record(
        FakeShower([FakeReuse({})]), (0.0, 0.0), tels, [0.0, 20.0, 40.0, 200.0]
    )
    assert rec["W"].sum() == 0.0
    assert rec["A"].sum() == pytest.approx(2 * math.pi * 25)


def test_reuse_offset_moves_the_sampling_disk():
    tels = _tels([(0.0, 0.0)])
    base = mr._shower_record(FakeShower([FakeReuse({})]), (0.0, 0.0), tels, [0.0, 10.0])
    moved = mr._shower_record(
        FakeShower([FakeReuse({}, ox=50.0)]), (0.0, 0.0), tels, [0.0, 10.0]
    )
    assert base["A"].sum() == pytest.approx(
        math.pi * 25
    )  # telescope inside the 10 m annulus limit
    assert moved["A"].sum() == pytest.approx(0.0)
    near = mr._shower_record(
        FakeShower([FakeReuse({}, ox=8.0)]), (0.0, 0.0), tels, [0.0, 10.0, 20.0]
    )
    assert near["A"].sum() > 0.0


def test_shower_without_impact_contributes_nothing():
    tels = _tels([(0.0, 0.0)])
    rec = mr._shower_record(
        FakeShower([FakeReuse({0: FakeBunches([0.0], [0.0], [5.0])})]),
        None,
        tels,
        [0.0, 10.0],
    )
    assert rec["photons"] == 0.0
    assert rec["W"].sum() == 0.0 and rec["A"].sum() == 0.0


def test_ring_profile_recovers_known_radius_and_width():
    # full sampling coverage: A equals the annulus area; light Gaussian in radius
    R, sigma = 120.0, 6.0
    mid = 0.5 * (FINE[1:] + FINE[:-1])
    area = np.pi * (FINE[1:] ** 2 - FINE[:-1] ** 2)
    dens = np.exp(-0.5 * ((mid - R) / sigma) ** 2)
    W = dens * area
    radius, w68 = mr.ring_profile(W, area, FINE)
    assert radius == pytest.approx(R, rel=0.01)
    # 68 % half width of a Gaussian in radius is sigma (annulus weighting shifts it slightly)
    assert w68 == pytest.approx(sigma, rel=0.1)


def test_ring_profile_is_independent_of_sampling_density():
    R = 80.0
    mid = 0.5 * (FINE[1:] + FINE[:-1])
    area = np.pi * (FINE[1:] ** 2 - FINE[:-1] ** 2)
    dens = np.exp(-0.5 * ((mid - R) / 4.0) ** 2)
    r1, _ = mr.ring_profile(dens * area, area, FINE)
    r2, _ = mr.ring_profile(
        3.0 * dens * area * 0.5, 0.5 * area, FINE
    )  # 1.5x light/density
    assert r2 == pytest.approx(r1)


def test_anchor_zero_for_straight_muon_at_core_plane_time_zero():
    h, obs, zen = 15001.15, 2156.0, 20.0
    shift = c7_time_shift_ns(h, zen)
    # straight muon through the core: t_clock = (h - obs) / (cos(theta) c)
    t_clock = (h - obs) / (math.cos(math.radians(zen)) * C_LIGHT_M_PER_NS)
    assert t_clock == pytest.approx(45596.6, abs=0.1)
    assert mr._c7_muon_anchor_ns(t_clock, 0.0, 0.0, zen, shift, obs) == pytest.approx(
        0.0, abs=1e-6
    )


def _records(scale: float, n: int = 40, seed: int = 3, radius: float = 100.0):
    rng = np.random.default_rng(seed)
    R = radius
    mid = 0.5 * (FINE[1:] + FINE[:-1])
    area = np.pi * (FINE[1:] ** 2 - FINE[:-1] ** 2)
    out = {}
    for i in range(n):
        dens = np.exp(-0.5 * ((mid - R) / 5.0) ** 2) * scale * (1 + 0.01 * rng.normal())
        out[i] = {
            "W": dens * area,
            "A": area.copy(),
            "tc": np.array([10.0, 10.0 * 0.5 * scale]),
            "impact": (0.0, 0.0),
            "photons": float(dens.sum()),
            "anchor": 0.0,
        }
    return out


def test_identical_codes_give_unit_ratios():
    recs = _records(1.0)
    rows = mr.compute_metrics(
        {"c7": recs, "c8": recs}, COARSE, FINE, n_boot=100, seed=1
    )
    ratios = [
        r
        for r in rows
        if r["metric"] == "light_per_impact_bin_ratio" and r["value"] is not None
    ]
    assert ratios
    for r in ratios:
        assert r["value"] == pytest.approx(1.0)
        assert r["lo"] <= 1.0 <= r["hi"]
    rad = next(r for r in rows if r["metric"] == "ring_radius_ratio")
    wid = next(r for r in rows if r["metric"] == "ring_width_68_ratio")
    assert rad["value"] == pytest.approx(1.0)
    assert wid["value"] == pytest.approx(1.0)
    assert rad["verdict"] == "PASS"
    assert next(r for r in rows if r["metric"] == "anchor_c8_ns")["verdict"] == "PASS"


def test_doubled_light_doubles_bin_ratio_but_not_ring_radius():
    rows = mr.compute_metrics(
        {"c7": _records(1.0), "c8": _records(2.0)}, COARSE, FINE, n_boot=100, seed=1
    )
    for r in rows:
        if r["metric"] == "light_per_impact_bin_ratio" and r["value"] is not None:
            assert r["value"] == pytest.approx(2.0)
            assert r["verdict"] == "FAIL"
    rad = next(r for r in rows if r["metric"] == "ring_radius_ratio")
    assert rad["value"] == pytest.approx(1.0)


def test_time_difference_is_reported_with_its_sign():
    r7 = _records(1.0)
    r8 = _records(1.0)
    for r in r8.values():
        r["tc"] = np.array([10.0, 10.0 * 0.5 + 10.0 * 0.3])  # C8 later by 0.3 ns
    rows = mr.compute_metrics({"c7": r7, "c8": r8}, COARSE, FINE, n_boot=100, seed=1)
    dt = next(r for r in rows if r["metric"] == "ring_time_c8_minus_c7_ns")
    assert dt["value"] == pytest.approx(0.3)
    assert dt["verdict"] == "FAIL"


def test_compute_metrics_blocked_without_impacts():
    empty = {
        0: {
            "W": np.zeros(len(FINE) - 1),
            "A": np.zeros(len(FINE) - 1),
            "tc": np.zeros(2),
            "impact": None,
            "photons": 0.0,
            "anchor": float("nan"),
        }
    }
    with pytest.raises(mr.Blocked):
        mr.compute_metrics({"c7": empty, "c8": empty}, COARSE, FINE, n_boot=10)


def test_cli_blocked_without_raw(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(
        '{"id": "shower.x", "primary": "mu-", "block_size": 5, "zenith_deg": 20, '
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


def test_point_estimate_lies_inside_its_interval():
    # C8 ring 10 % larger, C8 light doubled: every row must contain its own point estimate
    rows = mr.compute_metrics(
        {"c7": _records(1.0, radius=100.0), "c8": _records(2.0, radius=110.0)},
        COARSE,
        FINE,
        n_boot=300,
        seed=5,
    )
    checked = 0
    for r in rows:
        if r.get("lo") is None or r["value"] is None:
            continue
        checked += 1
        assert r["lo"] <= r["value"] <= r["hi"], r["metric"]
    assert checked >= 5
    rad = next(r for r in rows if r["metric"] == "ring_radius_ratio")
    assert rad["value"] == pytest.approx(1.10, rel=0.02)  # C8 / C7, not the inverse
