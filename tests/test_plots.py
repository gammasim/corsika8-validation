"""Plot functions on synthetic metrics and tables (files are written, series are correct)."""

import json
import math

import numpy as np
import pyarrow.parquet as pq

from corsika8_validation import lightpool as lp
from corsika8_validation import plots


def _row(metric, r_lo, r_hi, value, lo=None, hi=None):
    return {
        "metric": metric,
        "bin": {"r_lo_m": r_lo, "r_hi_m": r_hi, "az_lo_deg": 0.0, "az_hi_deg": 360.0},
        "value": value,
        "lo": value - 0.01 if lo is None else lo,
        "hi": value + 0.01 if hi is None else hi,
        "n_c7": 10,
        "n_c8": 10,
    }


CASE = {
    "id": "lightpool.synthetic",
    "zenith_deg": 20.0,
    "azimuth_deg": 0.0,
    "gates": [
        {
            "metric": "lp_density_ratio",
            "select": {"r_max_m": 300},
            "kind": "ratio",
            "tol": 0.05,
        },
        {
            "metric": "lp_density_ratio",
            "select": {"r_min_m": 300},
            "kind": "ratio",
            "tol": 0.10,
        },
        {
            "metric": "lp_t_mean_diff_ns",
            "select": {"r_max_m": 300},
            "kind": "difference",
            "tol": 0.1,
        },
    ],
    "analysis": {
        "radial_edges_m": [0, 100, 200, 300, 400],
        "lightpool": {"hist_r_ranges_m": [[0, 200], [200, 400]]},
    },
}


def _metrics():
    edges = [(0, 100), (100, 200), (200, 300), (300, 400)]
    rows = []
    for lo, hi in edges:
        rows += [
            _row("lp_density_ratio", lo, hi, 1.02),
            _row("lp_density_ratio_ground", lo, hi, 0.99),
            _row("lp_density_c7", lo, hi, 0.05),
            _row("lp_density_c8", lo, hi, 0.051),
            _row("lp_density_ground_c7", lo, hi, 0.05),
            _row("lp_density_ground_c8", lo, hi, 0.0495),
            _row("lp_t_mean_diff_ns", lo, hi, 0.02),
            _row("lp_t_mean_c7", lo, hi, 5.0),
            _row("lp_t_mean_c8", lo, hi, 5.02),
            _row("lp_t_rms_ratio", lo, hi, 1.01),
            _row("lp_t_rms_c7", lo, hi, 3.0),
            _row("lp_t_rms_c8", lo, hi, 3.03),
            _row("lp_angle_mean_diff_deg", lo, hi, 0.001),
            _row("lp_angle_mean_c7", lo, hi, 1.0),
            _row("lp_angle_mean_c8", lo, hi, 1.001),
            _row("lp_angle_width68_ratio", lo, hi, 1.0),
            _row("lp_angle_width68_c7", lo, hi, 0.5),
            _row("lp_angle_width68_c8", lo, hi, 0.5),
            _row("lp_emission_height_diff_m", lo, hi, 3.0),
            _row("lp_emission_height_c7", lo, hi, 9000.0),
            _row("lp_emission_height_c8", lo, hi, 9003.0),
        ]
    for az_lo in range(0, 360, 90):
        for name, v in (
            ("lp_density_ratio_az", 1.0),
            ("lp_density_az_c7", 0.05),
            ("lp_density_az_c8", 0.05),
            ("lp_t_mean_diff_az_ns", 0.0),
        ):
            rows.append(
                {
                    "metric": name,
                    "bin": {
                        "r_lo_m": 0.0,
                        "r_hi_m": 200.0,
                        "az_lo_deg": float(az_lo),
                        "az_hi_deg": float(az_lo + 90),
                    },
                    "value": v,
                    "lo": v - 0.01,
                    "hi": v + 0.01,
                    "n_c7": 5,
                    "n_c8": 5,
                }
            )
    rows.append(
        {
            "metric": "density_ratio",
            "bin": {
                "r_lo_m": 0.0,
                "r_hi_m": 100.0,
                "az_lo_deg": 0.0,
                "az_hi_deg": 360.0,
            },
            "value": 1.0,
            "lo": 0.97,
            "hi": 1.03,
            "n_c7": 5,
            "n_c8": 5,
        }
    )
    return rows


def _tables(n=40, seed=3):
    rng = np.random.default_rng(seed)
    g = lp.grid_layout()
    gx = np.array(g["x_m"], float)[:n]
    gy = np.array(g["y_m"], float)[:n]
    tabs = {}
    for code, scale in (("c7", 1.0), ("c8", 1.05)):
        dens = scale * np.exp(-0.5 * (np.hypot(gx, gy) / 150.0) ** 2)
        tabs[code] = {
            "gx": gx,
            "gy": gy,
            "photons": dens * math.pi * 25.0,
            "density": dens,
            "t_mean": 5.0 + rng.normal(0, 0.1, n) + (0.1 if code == "c8" else 0),
            "ang": 1.0 + rng.normal(0, 0.01, n),
            "valid": np.ones(n, bool),
        }
    return tabs


def test_gate_spans_respect_select():
    spans = plots.gate_spans(CASE, "lp_density_ratio", 400.0)
    assert (0.0, 300.0, 0.95, 1.05) in spans
    assert (300.0, 400.0, 0.9, 1.1) in spans
    assert plots.gate_spans(CASE, "lp_t_mean_diff_ns", 400.0) == [
        (0.0, 300.0, -0.1, 0.1)
    ]
    assert plots.gate_spans(CASE, "unknown", 400.0) == []


def test_radial_figure_writes_png_and_series(tmp_path):
    bins = [(0.0, 100.0), (100.0, 200.0)]
    v = np.array([1.0, 1.02])
    made = plots.radial_figure(
        tmp_path,
        "demo",
        "demo title",
        bins,
        "r [m]",
        delta=(v, v - 0.01, v + 0.01),
        delta_kind="ratio",
        delta_label="C8 / C7",
        spans=[(0.0, 200.0, 0.95, 1.05)],
        values={"c7": (v, v - 0.1, v + 0.1), "c8": (v * 1.1, v, v + 0.2)},
        value_label="value",
        log_values=True,
    )
    png, series = made
    assert png.exists() and png.stat().st_size > 1000
    t = pq.read_table(series).to_pylist()
    assert {r["panel"] for r in t} == {"values", "delta"}
    assert len(t) == 2 * 2 + 2


def test_shower_and_lightpool_plots_write_files(tmp_path):
    metrics = _metrics()
    made = plots.shower_plots(metrics, CASE, tmp_path)
    assert any(p.name == "shower-density-ratio.png" for p in made)
    made_lp = plots.lightpool_radial_plots(metrics, CASE, tmp_path)
    names = {p.name for p in made_lp}
    assert (
        "lp-density.png" in names
        and "lp-t-mean.png" in names
        and "lp-angle-width68.png" in names
    )
    for p in made + made_lp:
        assert p.exists()


def test_radial_series_skip_azimuth_bins():
    metrics = _metrics()
    rows = plots.radial_series(metrics, "lp_density_ratio_az")
    assert rows == []  # azimuth rows are not radial rows
    assert len(plots.radial_series(metrics, "lp_density_ratio")) == 4


def test_azimuth_plots_write_files(tmp_path):
    made = plots.azimuth_plots(_metrics(), CASE, tmp_path)
    pngs = [p for p in made if p.suffix == ".png"]
    assert len(pngs) == 1 and pngs[0].exists()


def test_ground_maps_write_png_and_table(tmp_path):
    made = plots.ground_maps(_tables(), CASE, tmp_path)
    png, table = made
    assert png.exists() and png.stat().st_size > 1000
    t = pq.read_table(table)
    assert t.num_rows == 40
    ratio = np.array(t.column("density_ratio").to_pylist())
    assert np.allclose(ratio, 1.05)


def test_ground_maps_need_both_codes(tmp_path):
    tabs = _tables()
    del tabs["c8"]
    assert plots.ground_maps(tabs, CASE, tmp_path) == []


def test_distribution_plots_from_histogram_table(tmp_path):
    rows = []
    for code, shift in (("c7", 0.0), ("c8", 1.0)):
        for gx in (10.0, 150.0, 350.0):
            for i in range(10):
                rows.append(
                    (code, 0, gx, 0.0, "time_ns", float(i), float(i + 1), 1.0 + shift)
                )
                rows.append(
                    (code, 0, gx, 0.0, "angle_axis_deg", 0.1 * i, 0.1 * i + 0.1, 1.0)
                )
    hists = {
        "code": np.array([r[0] for r in rows]),
        "gx": np.array([r[2] for r in rows]),
        "gy": np.array([r[3] for r in rows]),
        "quantity": np.array([r[4] for r in rows]),
        "bin_lo": np.array([r[5] for r in rows]),
        "bin_hi": np.array([r[6] for r in rows]),
        "count": np.array([r[7] for r in rows]),
    }
    made = plots.distribution_plots(hists, CASE, tmp_path)
    pngs = {p.name for p in made if p.suffix == ".png"}
    assert pngs == {"lp-time-distributions.png", "lp-angle-distributions.png"}


def test_load_lightpool_tables_and_main(tmp_path):
    """make_plots end to end on a written lightpool table (no hists: no distribution plots)."""
    import pyarrow as pa

    tabs = _tables(n=20)
    rows = []
    for code, t in tabs.items():
        for i in range(20):
            rows.append(
                {
                    "code": code,
                    "case_id": "lightpool.synthetic",
                    "gx_m": float(t["gx"][i]),
                    "gy_m": float(t["gy"][i]),
                    "photons": float(t["photons"][i]),
                    "density_m2": float(t["density"][i]),
                    "t_mean_ns": float(t["t_mean"][i]),
                    "angle_axis_mean_deg": float(t["ang"][i]),
                    "t_rms_ns": 1.0,
                }
            )
    table = pa.table(
        {
            k: pa.array(
                [r[k] for r in rows],
                pa.string() if k in ("code", "case_id") else pa.float64(),
            )
            for k in rows[0]
        }
    )
    path = tmp_path / "lightpool.parquet"
    pq.write_table(table, path)
    mpath = tmp_path / "metrics.json"
    mpath.write_text(
        json.dumps({"case_id": "lightpool.synthetic", "metrics": _metrics()})
    )
    cpath = tmp_path / "case.json"
    cpath.write_text(json.dumps(CASE))
    out = tmp_path / "plots"
    rc = plots.main(
        [
            "--case",
            str(cpath),
            "--metrics",
            str(mpath),
            "--lightpool",
            str(path),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    names = {p.name for p in out.iterdir()}
    assert (
        "ground-maps.png" in names
        and "lp-density.png" in names
        and "shower-density-ratio.png" in names
    )
    assert "lp-time-distributions.png" not in names


def test_overlay_plots_write_png_and_series(tmp_path):
    """One figure, one line per run: series rows carry the run label and the bands."""
    curves = [
        ("ref", _metrics()),
        ("defl0.05", [dict(r, value=r["value"] + 0.02) for r in _metrics()]),
    ]
    made = plots.overlay_plots(curves, CASE, tmp_path, stem="overlay-demo")
    assert [p.name for p in made] == ["overlay-demo.png", "overlay-demo.parquet"]
    assert made[0].stat().st_size > 0
    table = pq.read_table(made[1]).to_pydict()
    assert set(table["series"]) == {"ref", "defl0.05"}
    assert set(table["panel"]) == {"lp_density_ratio", "lp_t_rms_ratio"}
    ref = [
        v
        for v, s, p in zip(table["value"], table["series"], table["panel"])
        if s == "ref" and p == "lp_density_ratio"
    ]
    assert ref == [1.02, 1.02, 1.02, 1.02]


def test_overlay_cli_needs_pairs_and_writes_figure(tmp_path):
    import pytest

    cpath = tmp_path / "case.json"
    cpath.write_text(json.dumps(CASE))
    mpath = tmp_path / "metrics.json"
    mpath.write_text(
        json.dumps({"case_id": "lightpool.synthetic", "metrics": _metrics()})
    )
    out = tmp_path / "overlay"
    with pytest.raises(SystemExit):
        plots.main(["--case", str(cpath), "--overlay", "no-equals", "--out", str(out)])
    with pytest.raises(SystemExit):
        plots.main(["--case", str(cpath), "--out", str(out)])
    rc = plots.main(
        ["--case", str(cpath), "--overlay", f"ref={mpath}", "--out", str(out)]
    )
    assert rc == 0
    assert (out / "deflection-overlay.png").exists()
