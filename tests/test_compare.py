"""Compare tests on synthetic summary tables: duplicates, bootstrap grouping, binning, metrics."""

import json
import math

import numpy as np
import pytest

from corsika8_validation import compare, summary
from corsika8_validation.readers import (
    Bunches,
    ReuseLight,
    ShowerLight,
    Telescope,
    shower_direction,
)

TELS = (Telescope(0, 0.0, 0.0, 12.5, 12.5), Telescope(1, 50.0, 0.0, 12.5, 12.5))
CASE = {
    "id": "shower.test",
    "zenith_deg": 0.0,
    "azimuth_deg": 0.0,
    "analysis": {"radial_edges_m": [0, 40, 80], "azimuth_bins": 1},
}


def _b(photons, t, x=0.0, y=0.0):
    n = 1
    return Bunches(
        x_m=np.full(n, x),
        y_m=np.full(n, y),
        cx=np.zeros(n),
        cy=np.zeros(n),
        t_ns=np.full(n, t, float),
        zem_m=np.full(n, 10000.0),
        photons=np.full(n, photons, float),
        plane_z_m=0.0,
    )


def _b2(photons, t, x=0.0, y=0.0):
    """Two bunches of equal photons at t and t + 10 ns (non-zero rms)."""
    return Bunches(
        x_m=np.full(2, x),
        y_m=np.full(2, y),
        cx=np.zeros(2),
        cy=np.zeros(2),
        t_ns=np.array([t, t + 10.0]),
        zem_m=np.full(2, 10000.0),
        photons=np.full(2, photons / 2.0),
        plane_z_m=0.0,
    )


def _shower(code, idx, photons, t_shift=0.0, reuses=1):
    rl = []
    for r in range(reuses):
        bun = {
            0: _b2(photons, 5.0 + t_shift, 0.0, 0.0),
            1: _b2(photons, 15.0 + t_shift, 50.0, 0.0),
        }
        rl.append(ReuseLight(r, 0.0, 0.0, 0.0, bun))
    return ShowerLight(code=code, shower_index=idx, reuses=rl)


def _write(path, code, shower_list, block=0, block_size=10, case=CASE):
    rows, srows = [], []
    for sh in shower_list:
        sid = block * block_size + sh.shower_index
        r, total = summary.shower_rows(
            sh,
            case_id=case["id"],
            block=block,
            shower_id=sid,
            telescopes=TELS,
            direction=shower_direction(0.0, 0.0),
        )
        rows.extend(r)
        srows.append(
            {
                "code": code,
                "case_id": case["id"],
                "block": block,
                "shower_id": sid,
                "xmax_gcm2": 200.0 + sh.shower_index,
                "nmax": 1.0,
                "photons_total": total,
            }
        )
    return summary.write_tables(path, rows, srows)[0]


def test_duplicate_shower_across_files_rejected(tmp_path):
    p1 = _write(tmp_path / "a", "c7", [_shower("c7", 0, 10.0)], block=0)
    p2 = _write(tmp_path / "b", "c7", [_shower("c7", 0, 10.0)], block=0)
    with pytest.raises(ValueError, match="duplicate shower c7:0"):
        compare.load_code("c7", [p1, p2], CASE["id"])


def test_single_file_loads_with_shower_index(tmp_path):
    p = _write(
        tmp_path / "a", "c7", [_shower("c7", i, 10.0) for i in range(3)], block=0
    )
    d = compare.load_code("c7", [p], CASE["id"])
    assert d.n_showers == 3
    assert list(d.shower_ids) == [0, 1, 2]
    assert np.allclose(d.xmax, [200.0, 201.0, 202.0])
    assert list(d.n_reuse) == [1, 1, 1]


def test_radial_and_azimuth_geometry():
    d = compare.CodeData(
        code="c7",
        shower_ids=np.array([0]),
        sidx=np.zeros(3, int),
        reuse_id=np.zeros(3, int),
        tel_x=np.array([0.0, 50.0, 0.0]),
        tel_y=np.array([0.0, 0.0, 50.0]),
        tel_z=np.full(3, 12.5),
        off_x=np.zeros(3),
        off_y=np.zeros(3),
        photons=np.ones(3),
        density=np.ones(3),
        t_mean=np.ones(3),
        t_rms=np.ones(3),
        xmax=np.array([1.0]),
        n_reuse=np.array([1]),
    )
    r, az = compare.row_geometry(d, shower_direction(0.0, 0.0))
    # zenith 0: shower-plane distance is the horizontal distance
    assert np.allclose(r, [0.0, 50.0, 50.0])
    # e1 = north (x), e2 = a x e1 = west (-y): (0,50) lies at 270 deg
    assert np.allclose(az[1:], [0.0, 270.0])


def test_radial_bins_lower_inclusive_upper_exclusive():
    assert compare.radial_bins([0, 40, 80]) == [(0, 40), (40, 80)]
    r = np.array([0.0, 39.9, 40.0, 79.9, 80.0])
    m0 = compare._mask("r", 0, 40, r, np.zeros_like(r))
    m1 = compare._mask("r", 40, 80, r, np.zeros_like(r))
    assert m0.tolist() == [True, True, False, False, False]
    assert m1.tolist() == [False, False, True, True, False]
    with pytest.raises(ValueError):
        compare.radial_bins([0, 40, 30])


def test_bin_dict_keys():
    d = compare._bin_dict("r", 0.0, 40.0)
    assert set(d) == {"r_lo_m", "r_hi_m", "az_lo_deg", "az_hi_deg"}
    assert d["az_hi_deg"] == 360.0
    a = compare._bin_dict("a", 90.0, 180.0)
    assert a["r_lo_m"] is None and a["az_lo_deg"] == 90.0


def test_bootstrap_keeps_whole_showers_together():
    # two showers with different values; resampling only shower 1 must return exactly its value
    n = 2
    mats8 = [np.array([[10.0], [30.0]]), np.ones((n, 1))]
    mats7 = [np.array([[1.0], [1.0]]), np.ones((n, 1))]
    idx8 = np.ones(
        (compare.BOOTSTRAP_B, n), dtype=int
    )  # every replicate draws shower 1 twice
    idx7 = np.zeros((compare.BOOTSTRAP_B, n), dtype=int)
    stat = lambda s8, s7: compare._ratio(s8[0], s8[1]) / compare._ratio(s7[0], s7[1])
    value, lo, hi = compare._metric_values(stat, mats8, mats7, idx8, idx7)
    assert math.isclose(value[0], 20.0 / 1.0)  # mean of 10 and 30 over mean of 1 and 1
    assert math.isclose(lo[0], 30.0) and math.isclose(hi[0], 30.0)


def test_bootstrap_indices_shape_and_seed():
    a, b = compare._bootstrap_indices(7, 5)
    a2, b2 = compare._bootstrap_indices(7, 5)
    assert a.shape == (compare.BOOTSTRAP_B, 7) and b.shape == (compare.BOOTSTRAP_B, 5)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)
    assert a.max() < 7 and b.max() < 5


def _two_codes(tmp_path, c8_scale=2.0, c8_dt=3.0, n=4):
    p7 = _write(
        tmp_path / "c7", "c7", [_shower("c7", i, 10.0) for i in range(n)], block=0
    )
    p8 = _write(
        tmp_path / "c8",
        "c8",
        [_shower("c8", i, 10.0 * c8_scale, t_shift=c8_dt) for i in range(n)],
        block=0,
    )
    c7 = compare.load_code("c7", [p7], CASE["id"])
    c8 = compare.load_code("c8", [p8], CASE["id"])
    return c7, c8


def test_metrics_exact_for_constant_ratios(tmp_path):
    c7, c8 = _two_codes(tmp_path)
    entries = compare.compute_metrics(c7, c8, CASE)
    by = {}
    for e in entries:
        by.setdefault(e["metric"], []).append(e)
    # density: radial bins 0-40 (tel 0) and 40-80 (tel 1); C8 = 2 x C7 everywhere
    dr = [e for e in by["density_ratio"] if e["bin"]["r_lo_m"] is not None]
    assert len(dr) == 2
    assert math.isclose(dr[0]["value"], 2.0) and math.isclose(dr[0]["lo"], 2.0)
    assert math.isclose(dr[1]["value"], 2.0)
    assert dr[0]["bin"] == {
        "r_lo_m": 0,
        "r_hi_m": 40,
        "az_lo_deg": 0.0,
        "az_hi_deg": 360.0,
    }
    assert dr[0]["n_c7"] == 4 and dr[0]["n_c8"] == 4
    # time shifted by +3 ns in C8
    tm = by["t_mean_diff_ns"]
    assert all(math.isclose(e["value"], 3.0) for e in tm)
    assert all(math.isclose(e["lo"], 3.0) and math.isclose(e["hi"], 3.0) for e in tm)
    # rms identical
    assert all(math.isclose(e["value"], 1.0) for e in by["t_rms_ratio"])
    # light ratio 2 (total per shower, all telescopes)
    assert math.isclose(by["light_ratio"][0]["value"], 2.0)
    assert by["light_ratio"][0]["bin"] == {}
    assert math.isclose(by["xmax_diff_gcm2"][0]["value"], 0.0)


def test_azimuth_bins_entries_and_run_compare(tmp_path):
    case = dict(CASE, analysis={"radial_edges_m": [0, 40, 80], "azimuth_bins": 2})
    p7 = _write(
        tmp_path / "c7", "c7", [_shower("c7", i, 10.0) for i in range(3)], case=case
    )
    p8 = _write(
        tmp_path / "c8", "c8", [_shower("c8", i, 20.0) for i in range(3)], case=case
    )
    out = tmp_path / "metrics.json"
    compare.run_compare(case, [p7], [p8], out)
    data = json.loads(out.read_text())
    az = [
        e
        for e in data["metrics"]
        if e["metric"] == "density_ratio" and e["bin"]["r_lo_m"] is None
    ]
    assert len(az) == 2
    assert az[0]["bin"] == {
        "r_lo_m": None,
        "r_hi_m": None,
        "az_lo_deg": 0.0,
        "az_hi_deg": 180.0,
    }
    # zenith 0: both telescopes (x = 0 and 50 m) have azimuth 0 -> first bin holds all rows
    assert math.isclose(az[0]["value"], 2.0)
    assert az[1]["value"] is None  # empty bin
    for e in data["metrics"]:
        assert set(e) == {"metric", "bin", "value", "lo", "hi", "n_c7", "n_c8"}


def test_main_rejects_missing_args():
    with pytest.raises(SystemExit):
        compare.main(["--case", "x.json"])


def test_paired_metrics_identical_and_independent():
    import numpy as np

    from corsika8_validation.compare import CodeData, paired_metrics

    def data(ids, dens):
        n = len(ids)
        return CodeData(
            code="x",
            shower_ids=np.array(ids),
            sidx=np.arange(n),
            reuse_id=np.zeros(n),
            tel_x=np.zeros(n),
            tel_y=np.zeros(n),
            tel_z=np.zeros(n),
            off_x=np.zeros(n),
            off_y=np.zeros(n),
            photons=np.array(dens) * 10,
            density=np.array(dens, float),
            t_mean=np.ones(n),
            t_rms=np.ones(n),
            xmax=np.full(n, np.nan),
            n_reuse=np.ones(n, int),
        )

    same = paired_metrics(data([0, 1], [10.0, 20.0]), data([0, 1], [10.0, 21.0]))
    by = {e["metric"]: e["value"] for e in same}
    assert abs(by["paired_density_rel_diff_max"] - 1 / 21) < 1e-12
    assert by["paired_t_mean_absdiff_max_ns"] == 0.0
    assert paired_metrics(data([0, 1], [1.0, 1.0]), data([2, 3], [1.0, 1.0])) == []
