"""Tests for atmosphere_compare on a synthetic exponential atmosphere. The 'C8' outputs are written
from the Python reference itself, so every comparison must agree; a deliberate perturbation must fail
the n-1 gate. No C8 run is needed."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pytest
from test_atmosphere_ref import RHO0, TOP_KM, _exp_table, _thick_analytic

from corsika8_validation import atmosphere_compare as cmp
from corsika8_validation import atmosphere_ref as ar
from corsika8_validation.gates import evaluate

OBSLEV_M = 1000.0


def _write(path: Path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _fake_c8(tmp_path: Path, perturb_n1: float = 1.0) -> Path:
    prof = ar.read_atmprof(_exp_table(tmp_path / "exp.dat"))
    atm = ar.C7Atmosphere(prof, OBSLEV_M)
    c8 = tmp_path / "c8"
    c8.mkdir()
    h = np.arange(0.0, 37000.0 + 1.0, 500.0)
    n1 = atm.n1(h)
    _write(
        c8 / "nh.csv",
        ["h_m", "n1_tabulated", "n1_refraction_table"],
        [[hh, a, a * perturb_n1] for hh, a in zip(h, n1)],
    )
    hx = np.arange(
        2000.0, 30000.0, 1000.0
    )  # log-spline reference is exact to 1e-4 below 30 km here
    _write(
        c8 / "rhox.csv",
        ["h_m", "rho_gcm3", "x_vertical_gcm2"],
        [
            [hh, float(RHO0 * math.exp(-hh / 8000.0)), float(_thick_analytic(hh))]
            for hh in hx
        ],
    )
    zens = [20.0, 40.0]
    sl_rows = []
    for z in zens:
        for hh in (5000.0, 10000.0):
            sl_rows.append(
                [
                    z,
                    hh,
                    ar.slant_spherical(
                        atm.rho_spline, hh, math.radians(z), TOP_KM * 1000.0
                    ),
                ]
            )
    _write(c8 / "slant.csv", ["zenith_deg", "h_m", "slant_depth_gcm2"], sl_rows)
    hg_rows = []
    for z in zens:
        for dist in (2000.0, 4000.0):
            tan_h = 5000.0
            sph = tan_h + dist * dist / (2 * ar.EARTH_RADIUS_M)
            hg_rows.append([z, dist, sph, tan_h])
    _write(
        c8 / "heights.csv",
        [
            "zenith_deg",
            "distance_along_axis_m",
            "spherical_alt_m",
            "tangent_plane_height_m",
        ],
        hg_rows,
    )
    rf_rows = []
    for hh in (5000.0, 10000.0, 20000.0):
        for z in (0.0, 20.0, 40.0):
            dx, dt, _ = atm.raybnd(hh, math.radians(z))
            rf_rows.append([hh, z, dx, dt])
    _write(
        c8 / "refraction.csv",
        ["emission_height_m", "zenith_deg", "dx_m", "dt_ns"],
        rf_rows,
    )
    return c8


def _run(tmp_path, c8_dir, out_name="out"):
    prof = _exp_table(tmp_path / "exp.dat")
    args = argparse.Namespace(
        c8_dir=c8_dir,
        atmprof=prof,
        obslev=OBSLEV_M,
        c7_log=None,
        thinned_c8_dir=None,
        out=tmp_path / out_name,
    )
    return cmp.run(args)


def _value(result, metric, **bin_):
    vals = [
        r["value"]
        for r in result["metrics"]
        if r["metric"] == metric and all(r["bin"].get(k) == v for k, v in bin_.items())
    ]
    assert vals, f"no row for {metric} {bin_}"
    return vals


def test_self_consistent_c8_outputs_pass_gates(tmp_path):
    c8 = _fake_c8(tmp_path)
    result = _run(tmp_path, c8)
    names = {r["metric"] for r in result["metrics"]}
    for required in (
        "n1_reldiff_max",
        "n1_rows_absdiff_max",
        "n1_interp_residual_max",
        "x_reldiff_max_above_2km",
        "slant_planar_vs_spherical",
        "height_gap_max_m",
        "dn1_from_height_gap",
        "refraction_dx_absdiff_max_m",
        "refraction_dt_absdiff_max_ns",
        "refraction_vs_raytracer_dx_max_m",
        "straight_offset_max_m",
    ):
        assert required in names
    assert max(_value(result, "n1_reldiff_max")) < 1e-12
    assert max(_value(result, "refraction_dx_absdiff_max_m")) < 1e-9
    assert max(_value(result, "refraction_dt_absdiff_max_ns")) < 1e-9
    assert max(_value(result, "x_reldiff_max_above_2km")) < 5e-3
    assert all(v > 0 for v in _value(result, "straight_offset_max_m"))
    rows = [
        {
            "metric": r["metric"],
            "bin": r["bin"],
            "value": r["value"],
            "lo": r["lo"],
            "hi": r["hi"],
        }
        for r in result["metrics"]
        if r["metric"] in cmp.GATED
    ]
    gates = [
        {"metric": m, "kind": "difference", "tol": tol}
        for m, tol in cmp.GATED.items()
        if m in {r["metric"] for r in rows}
    ]
    assert evaluate(gates, rows)["status"] == "PASS"
    assert (tmp_path / "out" / "metrics.json").is_file()
    assert any(p.endswith(".parquet") for p in result["plots"])


def test_perturbed_index_fails_the_n1_gate(tmp_path):
    c8 = _fake_c8(tmp_path, perturb_n1=1.0 + 1e-4)
    result = _run(tmp_path, c8, out_name="out2")
    assert max(_value(result, "n1_reldiff_max", pair="c8_refr_vs_c7")) == pytest.approx(
        1e-4, rel=1e-3
    )
    rows = [
        {
            "metric": r["metric"],
            "bin": r["bin"],
            "value": r["value"],
            "lo": r["lo"],
            "hi": r["hi"],
        }
        for r in result["metrics"]
        if r["metric"] == "n1_reldiff_max"
    ]
    gates = [{"metric": "n1_reldiff_max", "kind": "difference", "tol": 1e-5}]
    assert evaluate(gates, rows)["status"] == "FAIL"


def test_missing_column_is_reported(tmp_path):
    c8 = _fake_c8(tmp_path)
    (c8 / "rhox.csv").write_text("h_m,rho_gcm3\n1000,1e-3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="x_vertical_gcm2"):
        _run(tmp_path, c8, out_name="out3")


def test_table_x_inconsistency_is_reported_not_gated(tmp_path):
    """The C8 gate compares C8 with the integral of the table density (C8 interpolation). A table
    whose thickness column is 2 % too large is an input-table issue: it must appear in the separate
    table metrics with its size, and must not fail the C8 X gate."""
    c8 = _fake_c8(tmp_path)
    base = tmp_path / "exp.dat"
    lines = []
    for line in base.read_text(encoding="utf-8").splitlines():
        cols = line.split()
        if line.startswith("#") or len(cols) < 4:
            lines.append(line)
            continue
        cols[2] = f"{float(cols[2]) * 1.02:.8e}"
        lines.append(" ".join(cols))
    perturbed = tmp_path / "exp_x2pct.dat"
    perturbed.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = argparse.Namespace(
        c8_dir=c8,
        atmprof=perturbed,
        obslev=OBSLEV_M,
        c7_log=None,
        thinned_c8_dir=None,
        out=tmp_path / "out_x2pct",
    )
    result = cmp.run(args)
    assert max(_value(result, "x_reldiff_max_above_2km")) < 5e-3
    # 2 % plus the unperturbed difference of the analytic exponential table (about 7e-5)
    assert max(_value(result, "table_x_vs_rho_integral_reldiff_max")) == pytest.approx(
        0.02, abs=1e-3
    )
    assert all(
        v == pytest.approx(0.02, abs=1e-3)
        for v in _value(result, "table_x_vs_rho_integral_reldiff")
    )
    slant = _value(result, "slant_obslev_table_column_minus_c8_gcm2", zenith_deg=20.0)
    assert slant[0] > 0.0
