"""Light-pool observables, layouts, histograms, ellipticity and comparison on synthetic data."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from corsika8_validation import lightpool as lp
from corsika8_validation.readers import Bunches, ReuseLight, Telescope, shower_direction

C = 0.299792458


def _bunches(cx, cy, t, zem, photons, plane_z=5.0, x=None, y=None):
    n = len(t)
    z = np.zeros(n)
    return Bunches(
        x_m=np.zeros(n) if x is None else np.asarray(x, float),
        y_m=np.zeros(n) if y is None else np.asarray(y, float),
        cx=np.asarray(cx, float),
        cy=np.asarray(cy, float),
        t_ns=np.asarray(t, float),
        zem_m=np.asarray(zem, float) + z,
        photons=np.asarray(photons, float),
        plane_z_m=plane_z,
    )


def _case(**kw):
    case = {
        "id": "lightpool.test",
        "zenith_deg": 0.0,
        "azimuth_deg": 0.0,
        "analysis": {"radial_edges_m": [0.0, 10.0, 100.0]},
    }
    case.update(kw)
    return case


# ---- photon directions and statistics -----------------------------------------------
def test_photon_direction_angle_to_vertical_axis():
    th = math.radians(1.0)
    dirs = lp.photon_directions(np.array([math.sin(th)]), np.array([0.0]))
    assert np.isclose(np.linalg.norm(dirs[0]), 1.0)
    assert dirs[0][2] < 0  # ground-bound
    ang = lp.angle_deg(dirs, shower_direction(0.0, 0.0))
    assert math.isclose(ang[0], 1.0, abs_tol=1e-9)


def test_weighted_quantiles_uniform_and_weighted():
    v = np.arange(1.0, 101.0)
    q50 = lp.weighted_quantiles(v, np.ones_like(v), [0.5])[0]
    assert abs(q50 - 50.5) < 1.0
    # a single heavy value dominates the median
    w = np.ones(3)
    w[1] = 100.0
    assert lp.weighted_quantiles(np.array([0.0, 5.0, 10.0]), w, [0.5])[
        0
    ] == pytest.approx(5.0, abs=0.1)
    assert np.isnan(lp.weighted_quantiles(np.zeros(0), np.zeros(0), [0.5])[0])


def test_bunch_statistics_angle_time_height():
    th = math.radians(2.0)
    # half of the photons at 1 deg, half at 3 deg, times 10 and 20 ns, heights 9 and 11 km
    cx = np.array([math.sin(math.radians(1.0)), math.sin(math.radians(3.0))])
    cy = np.zeros(2)
    b = _bunches(cx, cy, [10.0, 20.0], [9000.0, 11000.0], [1.0, 1.0])
    arr = lp._bunch_arrays(
        b, shower_direction(0.0, 0.0), shower_direction(0.0, 0.0), 0.0
    )
    s = lp._stats(arr, 2)
    assert math.isclose(s["angle_axis_mean_deg"], 2.0, rel_tol=1e-9)
    # two points: the midpoint quantile interpolation clamps to the extremes, width = 2 deg
    assert s["angle_axis_w68_deg"] == pytest.approx(2.0, abs=1e-9)
    # time relative to the plane: plane delay of z = 5 m with a vertical axis is -5 / c
    dt = 5.0 / C
    assert math.isclose(s["t_mean_ns"], 15.0 + dt, rel_tol=1e-9)
    assert math.isclose(s["t_rms_ns"], 5.0, rel_tol=1e-9)
    assert math.isclose(s["emission_alt_m"], 10000.0, rel_tol=1e-12)
    assert s["n_bunches"] == 2
    assert th > 0


def test_angle_width68_of_uniform_sample():
    # angles uniform in [1, 3] deg, equal weights: central 68 % width = 0.68 * 2 deg
    n = 4001
    ang = np.linspace(1.0, 3.0, n)
    cx = np.sin(np.radians(ang))
    b = _bunches(cx, np.zeros(n), np.full(n, 1.0), np.full(n, 1000.0), np.ones(n))
    s = lp._stats(
        lp._bunch_arrays(
            b, shower_direction(0.0, 0.0), shower_direction(0.0, 0.0), 0.0
        ),
        n,
    )
    assert s["angle_axis_w68_deg"] == pytest.approx(1.36, abs=0.01)


def test_pointing_angle_is_zero_on_axis_and_changes_off_axis():
    axis = shower_direction(0.0, 0.0)
    cx = np.array([0.0])
    b = _bunches(cx, np.zeros(1), [1.0], [1000.0], [1.0])
    on = lp._stats(lp._bunch_arrays(b, axis, axis, 0.0), 1)
    assert on["angle_pointing_mean_deg"] == pytest.approx(0.0, abs=1e-9)
    off = lp._stats(lp._bunch_arrays(b, axis, shower_direction(2.0, 0.0), 0.0), 1)
    assert off["angle_pointing_mean_deg"] == pytest.approx(2.0, abs=1e-6)


def test_empty_and_zero_photon_telescope_gives_nan_statistics():
    axis = shower_direction(0.0, 0.0)
    assert lp._bunch_arrays(None, axis, axis, 0.0) is None
    b = _bunches([0.0], [0.0], [1.0], [1000.0], [0.0])
    assert lp._bunch_arrays(b, axis, axis, 0.0) is None
    s = lp._stats(None, 0)
    assert math.isnan(s["t_mean_ns"]) and s["n_bunches"] == 0


# ---- layouts ------------------------------------------------------------------------
def test_grid_layout_counts_and_spacing():
    g = lp.grid_layout()
    assert len(g["x_m"]) == 961 == len(g["y_m"])
    assert len(set(zip(g["x_m"], g["y_m"]))) == 961
    assert max(abs(v) for v in g["x_m"]) == 300.0
    assert g["z_m"] == 5.0 and g["radius_m"] == 5.0
    assert (0.0, 0.0) in set(zip(g["x_m"], g["y_m"]))


def test_ring_layout_counts_and_radii():
    r = lp.ring_layout()
    assert len(r["x_m"]) == 80
    radii = sorted({round(math.hypot(x, y), 1) for x, y in zip(r["x_m"], r["y_m"])})
    assert radii == [
        350.0,
        400.0,
        450.0,
        500.0,
        550.0,
        600.0,
        700.0,
        800.0,
        900.0,
        1000.0,
    ]


def test_c7_telescope_limit_respected():
    # C7 iact.c MAX_ARRAY_SIZE is 1000: the grid (961) must stay below it
    assert len(lp.grid_layout()["x_m"]) < 1000


# ---- case configuration ---------------------------------------------------------------
def test_lp_config_defaults_and_overrides():
    cfg = lp.lp_config(_case())
    assert cfg["radial_edges_m"] == [0.0, 10.0, 100.0]
    assert cfg["ground_edges_m"] == cfg["radial_edges_m"]
    assert cfg["az_bins"] == 12
    case = _case(
        analysis={
            "radial_edges_m": [0, 10],
            "lightpool": {"ground_edges_m": [0, 5], "az_bins": 4},
        }
    )
    cfg2 = lp.lp_config(case)
    assert cfg2["ground_edges_m"] == [0.0, 5.0] and cfg2["az_bins"] == 4


def test_histogram_edges_must_increase():
    with pytest.raises(ValueError):
        lp.hist_edges({"time_ns": [0.0, 0.0, 1.0]})


def test_pointing_default_and_explicit():
    axis = shower_direction(20.0, 30.0)
    assert np.allclose(
        lp.pointing_direction(_case(zenith_deg=20.0, azimuth_deg=30.0)), axis
    )
    p = lp.pointing_direction(
        _case(
            zenith_deg=20.0,
            azimuth_deg=30.0,
            pointing={"zenith_deg": 0.0, "azimuth_deg": 0.0},
        )
    )
    assert np.allclose(p, shower_direction(0.0, 0.0))


# ---- shower rows and histograms ---------------------------------------------------
def _shower(n_tel=2):
    tels = tuple(Telescope(i, 10.0 * i, 0.0, 5.0, 5.0) for i in range(n_tel))
    b0 = _bunches([0.0, 0.0], [0.0, 0.0], [1.0, 3.0], [9000.0, 9000.0], [2.0, 3.0])
    reuse = ReuseLight(
        reuse_id=0, offset_x_m=0.0, offset_y_m=0.0, area_weight=0.0, bunches={0: b0}
    )
    return SimpleNamespace(code="c8", shower_index=0, reuses=[reuse]), tels


def test_shower_rows_include_empty_telescopes_and_plane_radius():
    shower, tels = _shower(n_tel=2)
    axis = shower_direction(0.0, 0.0)
    rows = lp.shower_rows(
        shower,
        code="c8",
        case_id="x",
        block=0,
        shower_id=7,
        telescopes=tels,
        axis=axis,
        pointing=axis,
        shift_ns=0.0,
    )
    assert len(rows) == 2
    assert rows[0]["photons"] == pytest.approx(5.0)
    assert rows[0]["density_m2"] == pytest.approx(5.0 / (math.pi * 25.0))
    assert math.isnan(rows[1]["t_mean_ns"]) and rows[1]["photons"] == 0.0
    # vertical axis: plane distance is the horizontal distance from the core
    assert rows[1]["r_plane_m"] == pytest.approx(10.0)
    assert rows[1]["r_ground_m"] == pytest.approx(10.0)


def test_histograms_sum_to_photons():
    shower, tels = _shower(n_tel=1)
    axis = shower_direction(0.0, 0.0)
    edges = lp.hist_edges({})
    acc = {}
    lp.shower_rows(
        shower,
        code="c8",
        case_id="x",
        block=0,
        shower_id=0,
        telescopes=tels,
        axis=axis,
        pointing=axis,
        shift_ns=0.0,
        hist_edges_=edges,
        hist_acc=acc,
    )
    hist = lp._hist_rows(acc, edges, code="c8", case_id="x", block=0)
    time_total = sum(r["count"] for r in hist if r["quantity"] == "time_ns")
    assert time_total == pytest.approx(5.0)
    assert all(r["count"] > 0 for r in hist)


# ---- ellipticity ----------------------------------------------------------------------
def _grid_table(density_fn, code="c7", fine=False):
    if fine:  # 2 m spacing over +-600 m: discrete moments close to the continuum
        ax = np.arange(-600.0, 600.1, 2.0)
        gx, gy = (a.ravel() for a in np.meshgrid(ax, ax))
    else:
        g = lp.grid_layout()
        gx = np.array(g["x_m"], float)
        gy = np.array(g["y_m"], float)
    dens = density_fn(gx, gy)
    n = gx.size
    return lp.LPCode(
        code=code,
        n=1,
        sidx=np.zeros(n, dtype=np.int64),
        photons=dens * math.pi * 25.0,
        density=dens,
        valid=np.ones(n, dtype=bool),
        gx=gx,
        gy=gy,
        rp=np.hypot(gx, gy),
        rg=np.hypot(gx, gy),
        az=np.degrees(np.arctan2(gy, gx)) % 360.0,
        q={k: np.zeros(n) for k in lp.QUANT_KEYS},
    )


def test_ellipticity_of_known_elliptical_gaussian():
    sx, sy = 120.0, 60.0  # sigma_x = 2 sigma_y
    d = _grid_table(
        lambda x, y: np.exp(-0.5 * (x / sx) ** 2 - 0.5 * (y / sy) ** 2), fine=True
    )
    e = lp.ellipticity_moments(d, rmax=1e9)
    # continuum value (4 - 1) / (4 + 1) = 0.6; the 20 m layout is too coarse for sigma_y = 60 m
    val = lp.ellipticity_of([e.sum(axis=0)])
    assert val == pytest.approx(0.6, abs=0.02)


def test_ellipticity_of_round_distribution_is_zero_and_rotation_invariant():
    d = _grid_table(lambda x, y: np.exp(-0.5 * (x**2 + y**2) / 150.0**2), fine=True)
    assert lp.ellipticity_of([lp.ellipticity_moments(d, 1e9).sum(axis=0)]) < 1e-9
    # 45 degree rotated ellipse has the same ellipticity
    sx, sy = 120.0, 60.0

    def rot(x, y):
        u = (x + y) / math.sqrt(2)
        v = (-x + y) / math.sqrt(2)
        return np.exp(-0.5 * (u / sx) ** 2 - 0.5 * (v / sy) ** 2)

    d2 = _grid_table(rot, fine=True)
    val = lp.ellipticity_of([lp.ellipticity_moments(d2, 1e9).sum(axis=0)])
    assert val == pytest.approx(0.6, abs=0.02)


# ---- bootstrap grouping ------------------------------------------------------------------
def test_aggregate_groups_reuses_of_one_shower():
    # 3 rows: shower 0 has two reuses (rows 0, 1), shower 1 one row
    d = lp.LPCode(
        code="c7",
        n=2,
        sidx=np.array([0, 0, 1]),
        photons=np.array([1.0, 2.0, 4.0]),
        density=np.array([1.0, 2.0, 4.0]),
        valid=np.ones(3, bool),
        gx=np.zeros(3),
        gy=np.zeros(3),
        rp=np.zeros(3),
        rg=np.zeros(3),
        az=np.zeros(3),
        q={k: np.array([1.0, 1.0, 3.0]) for k in lp.QUANT_KEYS},
    )
    a = lp.aggregate(d, [np.ones(3, bool)])
    assert a["dens_sum"][:, 0].tolist() == [3.0, 4.0]
    assert a["dens_cnt"][:, 0].tolist() == [2.0, 1.0]
    # resampling shower 0 twice keeps its reuses together: its sums double
    counts = np.array([2.0, 0.0])
    assert (counts @ a["dens_sum"])[0] == pytest.approx(6.0)


def test_interval_matches_point_value_for_constant_ratio():
    # columns: summed value and count; mean = value / count is 2 for every resample
    a = np.stack([np.full(5, 2.0), np.ones(5)], axis=1)
    b = np.stack([np.full(4, 1.0), np.ones(4)], axis=1)
    idx_a = lp._bootstrap_indices(5)
    idx_b = lp._bootstrap_indices(4)
    v, lo, hi = lp._interval(
        lambda sa, sb: np.array([(sa[0][0] / sa[0][1]) / (sb[0][0] / sb[0][1])]),
        [a],
        idx_a,
        [b],
        idx_b,
    )
    assert v[0] == pytest.approx(2.0)
    assert lo[0] == pytest.approx(2.0) and hi[0] == pytest.approx(2.0)


# ---- end to end: summarize-like tables and compare -------------------------------------
def _write_tables(tmp_path, code, density_scale, t_shift):
    rows = []
    axis = shower_direction(0.0, 0.0)
    for sid in range(4):
        b = _bunches(
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0 + t_shift, 3.0 + t_shift],
            [9000.0, 9000.0],
            [2.0 * density_scale, 2.0 * density_scale],
        )
        reuse = ReuseLight(
            reuse_id=0, offset_x_m=0.0, offset_y_m=0.0, area_weight=0.0, bunches={0: b}
        )
        shower = SimpleNamespace(code=code, shower_index=sid, reuses=[reuse])
        tels = (Telescope(0, 5.0, 0.0, 5.0, 5.0),)
        rows += lp.shower_rows(
            shower,
            code=code,
            case_id="lightpool.test",
            block=0,
            shower_id=sid,
            telescopes=tels,
            axis=axis,
            pointing=axis,
            shift_ns=0.0,
        )
    return rows


def test_compare_detects_density_ratio_and_time_shift(tmp_path):
    case = _case(
        analysis={
            "radial_edges_m": [0.0, 10.0],
            "lightpool": {"radial_edges_m": [0.0, 10.0]},
        }
    )
    rows = _write_tables(tmp_path, "c7", 1.0, 0.0) + _write_tables(
        tmp_path, "c8", 2.0, 0.5
    )
    # one parquet with both codes

    t = lp._table(rows, lp.LP_COLUMNS, lp.LP_INT, lp.LP_STR)
    path = tmp_path / "lightpool.parquet"
    pq.write_table(t, path)
    entries = lp.compare_lightpool(case, [path])
    by = {(e["metric"]): e for e in entries if e["bin"].get("r_lo_m") == 0.0}
    assert by["lp_density_ratio"]["value"] == pytest.approx(2.0)
    assert by["lp_t_mean_diff_ns"]["value"] == pytest.approx(0.5)
    assert by["lp_t_rms_ratio"]["value"] == pytest.approx(1.0)
    # two bunches of 2 photons per shower: 4 photons in r = 5 m
    assert by["lp_density_c7"]["value"] == pytest.approx(4.0 / (math.pi * 25.0))
    assert by["lp_density_ratio"]["lo"] == pytest.approx(2.0)
    ell = {e["metric"]: e for e in entries if e["bin"] == {}}
    assert (
        ell["lp_ellipticity_c7"]["value"] is not None
    )  # one bunch per telescope: finite moments
    assert all(e["n_c7"] == 4 and e["n_c8"] == 4 for e in entries)


def test_write_metrics_append_replaces_old_lp_rows(tmp_path):
    out = tmp_path / "metrics.json"
    out.write_text(
        json.dumps(
            {
                "case_id": "x",
                "metrics": [
                    {
                        "metric": "density_ratio",
                        "bin": {},
                        "value": 1.0,
                        "lo": 1.0,
                        "hi": 1.0,
                        "n_c7": 1,
                        "n_c8": 1,
                    },
                    {
                        "metric": "lp_density_ratio",
                        "bin": {},
                        "value": 9.0,
                        "lo": 9.0,
                        "hi": 9.0,
                        "n_c7": 1,
                        "n_c8": 1,
                    },
                ],
            }
        )
    )
    new = [
        {
            "metric": "lp_t_mean_diff_ns",
            "bin": {},
            "value": 0.1,
            "lo": 0.0,
            "hi": 0.2,
            "n_c7": 1,
            "n_c8": 1,
        }
    ]
    lp.write_metrics(out, "x", new, append=True)
    rows = json.loads(out.read_text())["metrics"]
    names = [r["metric"] for r in rows]
    assert names == ["density_ratio", "lp_t_mean_diff_ns"]


def test_summarize_writes_tables_from_c8_like_run(tmp_path):
    """summarize() on a synthetic C8 run directory (config.yaml + light.parquet)."""
    import pyarrow as pa
    import yaml

    run = tmp_path / "run" / "out" / "cherenkov"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "n_tel": 1,
                "n_use": 1,
                "observers": {"a": {"id": 0, "position": [10.0, 0.0], "radius": 5.0}},
            }
        )
    )
    pq.write_table(
        pa.table(
            {
                "shower": pa.array([0, 0], pa.int64()),
                "obsId": pa.array([0, 0], pa.int64()),
                "hitX": pa.array([0.0, 0.0]),
                "hitY": pa.array([0.0, 0.0]),
                "dirX": pa.array([0.0, 0.0]),
                "dirY": pa.array([0.0, 0.0]),
                "emissionAlt": pa.array([9000.0, 9000.0]),
                "time": pa.array([1.0, 3.0]),
                "weight": pa.array([1.0, 1.0]),
            }
        ),
        run / "light.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "shower": pa.array([0], pa.int64()),
                "useId": pa.array([0], pa.int64()),
                "xOffset": pa.array([0.0]),
                "yOffset": pa.array([0.0]),
                "areaWeight": pa.array([0.0]),
            }
        ),
        run / "array_offsets.parquet",
    )
    case = {
        "id": "lightpool.synth",
        "primary": "gamma",
        "energy_gev": 100,
        "zenith_deg": 0.0,
        "azimuth_deg": 0.0,
        "showers": 1,
        "block_size": 1,
        "telescopes": {"x_m": [10.0], "y_m": [0.0], "z_m": 5.0, "radius_m": 5.0},
        "analysis": {"radial_edges_m": [0.0, 20.0]},
    }
    lp_path, hist_path = lp.summarize("c8", tmp_path / "run", case, 0, tmp_path / "out")
    t = pq.read_table(lp_path).to_pylist()
    assert len(t) == 1 and t[0]["photons"] == pytest.approx(2.0)
    assert t[0]["r_plane_m"] == pytest.approx(10.0)
    h = pq.read_table(hist_path).to_pylist()
    assert sum(r["count"] for r in h if r["quantity"] == "time_ns") == pytest.approx(
        2.0
    )
