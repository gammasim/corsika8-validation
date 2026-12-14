"""Atmosphere and propagation checks of validation plan section 2a: C8 driver outputs against the
Python reference in ``atmosphere_ref`` (C7 port, C7 5-layer fit, independent ray tracer).

Command: ``python -m corsika8_validation atmosphere --c8-dir DIR --atmprof FILE --obslev M
[--c7-log LOG] [--thinned-c8-dir DIR] --out DIR``. Writes ``DIR/metrics.json`` (rows
``{metric, bin, value, lo, hi}`` with lo = hi = value) and ``DIR/plots/*.png`` with a Parquet
file of the plotted series next to each PNG.

Expected C8 files (names and column names are matched tolerantly, see ``_ALIASES``):
  nh.csv              h_m, n1_tabulated, n1_refraction_table        (1 m grid, 0-100 km)
  nh_rows.csv         as nh.csv at the table rows (optional; else taken from nh.csv)
  rhox.csv            h_m, rho_gcm3, x_vertical_gcm2
  slant.csv           zenith_deg, h_m, slant_depth_gcm2
  heights.csv         zenith_deg, distance_along_axis_m, spherical_alt_m, tangent_plane_height_m
  refraction.csv      emission_height_m, zenith_deg, dx_m, dt_ns
Optional thinned run (--thinned-c8-dir): nh.csv of a C8 run whose table has every second row
removed; its n-1 at the full table rows gives the C8 interpolation residual.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import atmosphere_ref as ref

GATED = {
    "n1_reldiff_max": 1e-5,
    "n1_rows_absdiff_max": 1e-12,
    "x_reldiff_max_above_2km": 5e-3,
    "refraction_dx_absdiff_max_m": 1e-2,
    "refraction_dt_absdiff_max_ns": 1e-2,
}

_ALIASES = {
    "h_m": ["h_m", "height_m", "alt_m", "h"],
    "n1_tab": ["n1_tabulated", "n1_tab", "n_minus_1_tabulated"],
    "n1_refr": ["n1_refraction_table", "n1_refr_table", "n1_refraction"],
    "rho": ["rho_gcm3", "rho", "density_gcm3"],
    "x_v": ["x_vertical_gcm2", "x_v_gcm2", "x_gcm2", "thickness_gcm2"],
    "zenith": ["zenith_deg", "zenith", "theta_deg"],
    "slant": ["slant_depth_gcm2", "slant_gcm2", "slant"],
    "dist": ["distance_along_axis_m", "distance_m", "s_m"],
    "sph": ["spherical_alt_m", "spherical_altitude_m", "alt_sph_m"],
    "tan": ["tangent_plane_height_m", "tangent_height_m", "h_tangent_m"],
    "h_em": ["emission_height_m", "h_emission_m", "emission_alt_m"],
    "dx": ["dx_m"],
    "dt": ["dt_ns"],
}


# --------------------------------------------------------------------------- readers


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"missing C8 output {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        # the C8 driver documents its columns in leading '#' lines
        reader = csv.DictReader(
            line for line in handle if not line.lstrip().startswith("#")
        )
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file")
        names = [name.strip().lower() for name in reader.fieldnames]
        rows = [row for row in reader]
    columns: dict[str, list[float]] = {name: [] for name in names}
    for row in rows:
        for raw_name, name in zip(reader.fieldnames, names):
            try:
                columns[name].append(float(row[raw_name]))
            except TypeError, ValueError:
                columns[name].append(math.nan)
    return {name: np.asarray(values, dtype=float) for name, values in columns.items()}


def _pick(table: dict[str, np.ndarray], key: str, path: str) -> np.ndarray:
    for alias in _ALIASES[key]:
        if alias in table:
            return table[alias]
    raise ValueError(
        f"{path}: none of the columns {_ALIASES[key]} found (have {sorted(table)})"
    )


def _optional(table: dict[str, np.ndarray], key: str) -> np.ndarray | None:
    for alias in _ALIASES[key]:
        if alias in table:
            return table[alias]
    return None


def _load_c8(c8_dir: Path) -> dict:
    nh = _read_csv(c8_dir / "nh.csv")
    rows_path = c8_dir / "nh_rows.csv"
    nh_rows = _read_csv(rows_path) if rows_path.is_file() else None
    rhox = _read_csv(c8_dir / "rhox.csv")
    slant = _read_csv(c8_dir / "slant.csv")
    heights = _read_csv(c8_dir / "heights.csv")
    refraction = _read_csv(c8_dir / "refraction.csv")
    return {
        "nh": {
            "h": _pick(nh, "h_m", "nh.csv"),
            "tab": _pick(nh, "n1_tab", "nh.csv"),
            "refr": _pick(nh, "n1_refr", "nh.csv"),
        },
        "nh_rows": None
        if nh_rows is None
        else {
            "h": _pick(nh_rows, "h_m", "nh_rows.csv"),
            "tab": _pick(nh_rows, "n1_tab", "nh_rows.csv"),
            "refr": _pick(nh_rows, "n1_refr", "nh_rows.csv"),
        },
        "rhox": {
            "h": _pick(rhox, "h_m", "rhox.csv"),
            "rho": _pick(rhox, "rho", "rhox.csv"),
            "x": _pick(rhox, "x_v", "rhox.csv"),
        },
        "slant": {
            "zenith": _pick(slant, "zenith", "slant.csv"),
            "h": _pick(slant, "h_m", "slant.csv"),
            "x": _pick(slant, "slant", "slant.csv"),
        },
        "heights": {
            "zenith": _pick(heights, "zenith", "heights.csv"),
            "dist": _pick(heights, "dist", "heights.csv"),
            "sph": _pick(heights, "sph", "heights.csv"),
            "tan": _pick(heights, "tan", "heights.csv"),
        },
        "refraction": {
            "h": _pick(refraction, "h_em", "refraction.csv"),
            "zenith": _pick(refraction, "zenith", "refraction.csv"),
            "dx": _pick(refraction, "dx", "refraction.csv"),
            "dt": _pick(refraction, "dt", "refraction.csv"),
        },
    }


def _load_thinned(thinned_dir: Path) -> dict[str, np.ndarray]:
    nh = _read_csv(thinned_dir / "nh.csv")
    return {
        "h": _pick(nh, "h_m", "thinned nh.csv"),
        "tab": _pick(nh, "n1_tab", "thinned nh.csv"),
    }


# --------------------------------------------------------------------------- metrics helpers


def _row(metric: str, value: float | None, bin_: dict | None = None) -> dict:
    if value is None or not math.isfinite(value):
        value = None
    return {
        "metric": metric,
        "bin": bin_ or {},
        "value": value,
        "lo": value,
        "hi": value,
    }


def _max_or_none(values) -> float | None:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.max(arr)) if arr.size else None


def _log_table_spline(h_m: np.ndarray, y: np.ndarray):
    """Natural spline of log(y) over the table rows (h in metres, y > 0)."""
    x_cm = 100.0 * h_m
    coef = ref.natural_spline(x_cm, np.log(y))
    return x_cm, np.log(y), coef


def _eval_log_table(spline, h_m) -> np.ndarray:
    x_cm, ly, coef = spline
    return np.exp(ref.spline_eval(x_cm, ly, coef, 100.0 * np.asarray(h_m, dtype=float)))


def _zeniths(values: np.ndarray) -> list[float]:
    return sorted({round(float(v), 6) for v in values if math.isfinite(v)})


# --------------------------------------------------------------------------- metric computation


def compute_metrics(
    c8: dict,
    profile: ref.AtmProfile,
    atm: ref.C7Atmosphere,
    fit5: ref.Fit5 | None,
    thinned: dict | None,
    obs_level_m: float = 2156.0,
) -> tuple[list[dict], dict]:
    """Return (metric rows, series dict for the plots)."""
    metrics: list[dict] = []
    series: dict = {}
    top_m = float(profile.alt_km[-1]) * 1000.0
    table_h = profile.alt_km * 1000.0
    table_n1 = profile.n1
    table_x = profile.thick

    # --- n-1 on the 1 m grid: C8 tabulated, C8 refraction table, C7 port
    h = c8["nh"]["h"]
    n_tab = c8["nh"]["tab"]
    n_refr = c8["nh"]["refr"]
    n_c7 = atm.n1(h)
    series["n1"] = {"h": h, "c8_tab": n_tab, "c8_refr": n_refr, "c7": n_c7}
    pairs = {
        "c8_tab_vs_c7": (n_tab, n_c7),
        "c8_refr_vs_c7": (n_refr, n_c7),
        "c8_tab_vs_c8_refr": (n_tab, n_refr),
    }
    rel_pairs = {}
    for name, (a, b) in pairs.items():
        rel = np.abs(a - b) / np.abs(b)
        rel_pairs[name] = rel
        metrics.append(_row("n1_reldiff_max", _max_or_none(rel), {"pair": name}))
    series["n1_rel"] = rel_pairs
    series["n1_rel_h"] = h

    # --- exact agreement at the table rows
    if c8["nh_rows"] is not None:
        rows_h, rows_tab, rows_refr = (
            c8["nh_rows"]["h"],
            c8["nh_rows"]["tab"],
            c8["nh_rows"]["refr"],
        )
    else:
        idx = np.searchsorted(h, table_h)
        ok = (idx < h.size) & (np.abs(h[np.minimum(idx, h.size - 1)] - table_h) < 1e-6)
        rows_h = table_h[ok]
        rows_tab = n_tab[idx[ok]]
        rows_refr = n_refr[idx[ok]]
    exp_rows = profile.n1[np.searchsorted(table_h, rows_h)]
    metrics.append(
        _row(
            "n1_rows_absdiff_max",
            _max_or_none(np.abs(rows_tab - exp_rows)),
            {"source": "c8_tabulated"},
        )
    )
    metrics.append(
        _row(
            "n1_rows_absdiff_max",
            _max_or_none(np.abs(rows_refr - exp_rows)),
            {"source": "c8_refraction_table"},
        )
    )
    c7_rows = atm.n1(rows_h)
    # C7 port is evaluated on its 3 m fast grid, so its node error (~2e-12) is report-only
    metrics.append(
        _row(
            "n1_rows_c7port_absdiff_max",
            _max_or_none(np.abs(c7_rows - exp_rows)),
            {"source": "c7_port"},
        )
    )

    # --- interpolation residual, every second row removed (C7 spline on the thinned rows)
    keep = np.unique(
        np.append(np.arange(0, table_h.size, 2), table_h.size - 1)
    )  # always keep the top row
    removed = np.setdiff1d(np.arange(table_h.size), keep)
    thin_x = 100.0 * table_h[keep]
    thin_coef = ref.natural_spline(thin_x, np.log(table_n1[keep]))
    pred = np.exp(
        ref.spline_eval(
            thin_x, np.log(table_n1[keep]), thin_coef, 100.0 * table_h[removed]
        )
    )
    resid = np.abs(pred - table_n1[removed]) / table_n1[removed]
    metrics.append(
        _row(
            "n1_interp_residual_max",
            _max_or_none(resid),
            {"method": "c7_spline_thinned_rows"},
        )
    )
    series["resid"] = {"h": table_h[removed], "rel": resid}
    if thinned is not None:
        t_at = np.interp(table_h[removed], thinned["h"], thinned["tab"])
        t_resid = np.abs(t_at - table_n1[removed]) / table_n1[removed]
        metrics.append(
            _row(
                "n1_interp_residual_max",
                _max_or_none(t_resid),
                {"method": "c8_thinned_run"},
            )
        )

    # --- density and overburden: C8 against the table integrated with the density
    # interpolation of C8 itself (ref.table_grid_c8). The thickness column of the table is
    # not compared here; it is an input-table property, reported below.
    xr = c8["rhox"]
    sel = (xr["h"] >= 2000.0) & (xr["h"] <= 100000.0)
    sel_hi = (xr["h"] > 100000.0) & (xr["h"] <= table_h[-2])
    z_grid, _, x_grid = ref.table_grid_c8(profile)
    x_ref_all = np.interp(xr["h"], z_grid, x_grid)
    x_ref = x_ref_all[sel]
    x_rel = np.abs(xr["x"][sel] - x_ref) / x_ref
    metrics.append(
        _row(
            "x_reldiff_max_above_2km",
            _max_or_none(x_rel),
            {"quantity": "X_vs_table_rho_integral"},
        )
    )
    rho_ref = ref.table_density_c8(profile, xr["h"][sel])
    rho_rel = np.abs(xr["rho"][sel] - rho_ref) / rho_ref
    metrics.append(
        _row(
            "rho_reldiff_max_above_2km",
            _max_or_none(rho_rel),
            {"quantity": "rho_vs_table_c8_interpolation"},
        )
    )
    if np.any(sel_hi):
        x_hi = np.abs(xr["x"][sel_hi] - x_ref_all[sel_hi]) / x_ref_all[sel_hi]
        metrics.append(
            _row(
                "x_reldiff_max_100_115km",
                _max_or_none(x_hi),
                {"quantity": "X_vs_table_rho_integral"},
            )
        )

    # --- table input inconsistency (report only): thickness column against the integral of
    # the table density with the C8 interpolation, per table row and as maxima
    x_int_rows = np.interp(table_h, z_grid, x_grid)
    rows_ok = (x_int_rows > 0.0) & (table_x > 0.0)
    rows_sel = rows_ok & (table_h >= 2000.0) & (table_h <= 100000.0)
    dx_rows = table_x - x_int_rows
    safe_int = np.where(x_int_rows > 0, x_int_rows, 1.0)
    rel_rows = np.where(rows_ok, dx_rows / safe_int, np.nan)
    metrics.append(
        _row(
            "table_x_vs_rho_integral_reldiff_max",
            _max_or_none(np.abs(rel_rows[rows_sel])),
            {"range_km": "2-100"},
        )
    )
    below20 = rows_ok & (table_h <= 20000.0)
    metrics.append(
        _row(
            "table_x_vs_rho_integral_absdiff_max_gcm2",
            _max_or_none(np.abs(dx_rows[below20])),
            {"range_km": "0-20"},
        )
    )
    # the same rows against the natural spline of log(rho) (the interpolation that reproduces
    # the thickness column; see docs note)
    z_sp, _, x_sp = ref.table_grid_spline(profile)
    x_sp_rows = np.interp(table_h, z_sp, x_sp)
    safe_sp = np.where(x_sp_rows > 0, x_sp_rows, 1.0)
    rel_sp = np.where(rows_ok, np.abs(table_x - x_sp_rows) / safe_sp, np.nan)
    metrics.append(
        _row(
            "table_x_vs_rho_spline_reldiff_max",
            _max_or_none(rel_sp[rows_sel]),
            {"range_km": "2-100"},
        )
    )
    for k in range(table_h.size):
        if rows_ok[k]:
            metrics.append(
                _row(
                    "table_x_vs_rho_integral_reldiff",
                    float(rel_rows[k]),
                    {"h_km": round(float(table_h[k]) / 1000.0, 3)},
                )
            )
            metrics.append(
                _row(
                    "table_x_vs_rho_integral_gcm2",
                    float(dx_rows[k]),
                    {"h_km": round(float(table_h[k]) / 1000.0, 3)},
                )
            )

    x_tab_mask = table_x > 0.0
    x_spline = _log_table_spline(table_h[x_tab_mask], table_x[x_tab_mask])
    x_last = table_h[x_tab_mask][-1]
    series["x"] = {
        "h": xr["h"],
        "x_c8": xr["x"],
        "x_table": x_ref_all,
        "x_col": _eval_log_table(x_spline, np.clip(xr["h"], table_h[0], x_last)),
        "x_sel": sel,
    }
    series["rho"] = {"h": xr["h"], "rho_c8": xr["rho"]}

    # --- thickness against the C7 5-layer fit (report)
    if fit5 is not None:
        fsel = (xr["h"] >= 2000.0) & (xr["h"] <= 100000.0)
        fit_x = fit5.thickness(xr["h"][fsel])
        fit_rel = np.abs(xr["x"][fsel] - fit_x) / fit_x
        metrics.append(
            _row(
                "x_fit5_reldiff_max",
                _max_or_none(fit_rel),
                {"quantity": "X_vs_c7_fit5"},
            )
        )
        series["x"]["x_fit5"] = fit5.thickness(xr["h"])
    else:
        series["x"]["x_fit5"] = None

    # --- slant depth: planar (flat, X_v / cos) against spherical, same density (report)
    # slant depths use the density as C8 interpolates it (same as the X gate above)
    rho_func = lambda h: ref.table_density_c8(profile, h)
    sl = c8["slant"]
    series["slant"] = {}
    for zen in _zeniths(sl["zenith"]):
        m = np.isclose(sl["zenith"], zen)
        hs = sl["h"][m]
        c8_x = sl["x"][m]
        th = math.radians(zen)
        planar = []
        sph_ref = []
        for hh in hs:
            xv = ref.vertical_depth(rho_func, float(hh), top_m)
            planar.append(ref.slant_planar(xv, th))
            sph_ref.append(ref.slant_spherical(rho_func, float(hh), th, top_m))
        planar = np.array(planar)
        sph_ref = np.array(sph_ref)
        metrics.append(
            _row(
                "slant_planar_vs_spherical",
                _max_or_none(np.abs(planar / sph_ref - 1.0)),
                {"zenith_deg": zen},
            )
        )
        metrics.append(
            _row(
                "slant_c8_vs_spherical_ref",
                _max_or_none(np.abs(c8_x / sph_ref - 1.0)),
                {"zenith_deg": zen},
            )
        )
        series["slant"][zen] = {
            "h": hs,
            "c8": c8_x,
            "planar": planar,
            "spherical": sph_ref,
        }

    # --- slant depth at the observation level: C7 (table X column, flat X / cos) minus C8
    # (integrated density), report only. Equal to the input-table difference divided by cos.
    obs_c8 = float(np.interp(obs_level_m, xr["h"], xr["x"]))
    obs_col = float(_eval_log_table(x_spline, np.array([obs_level_m]))[0])
    for zen in (20.0, 40.0, 60.0):
        metrics.append(
            _row(
                "slant_obslev_table_column_minus_c8_gcm2",
                (obs_col - obs_c8) / math.cos(math.radians(zen)),
                {"zenith_deg": zen},
            )
        )

    # --- height convention: spherical altitude against tangent-plane height (report)
    hg = c8["heights"]
    series["gap"] = {}
    for zen in _zeniths(hg["zenith"]):
        m = np.isclose(hg["zenith"], zen)
        gap = hg["sph"][m] - hg["tan"][m]
        n_sph = atm.n1(hg["sph"][m])
        n_tan = atm.n1(hg["tan"][m])
        dn = np.abs(n_sph - n_tan) / n_sph
        metrics.append(
            _row("height_gap_max_m", _max_or_none(np.abs(gap)), {"zenith_deg": zen})
        )
        metrics.append(
            _row("dn1_from_height_gap", _max_or_none(dn), {"zenith_deg": zen})
        )
        series["gap"][zen] = {"dist": hg["dist"][m], "gap": gap, "dn_rel": dn}

    # --- refraction: C8 against RAYBND (C7 port) and against the fine-step ray tracer
    rf = c8["refraction"]
    h_em = rf["h"]
    zen_rad = np.radians(rf["zenith"])
    c7_dx = np.empty(h_em.size)
    c7_dt = np.empty(h_em.size)
    for i in range(h_em.size):
        dx, dt, _ = atm.raybnd(float(h_em[i]), float(zen_rad[i]))
        c7_dx[i] = dx
        c7_dt[i] = dt
    metrics.append(
        _row("refraction_dx_absdiff_max_m", _max_or_none(np.abs(rf["dx"] - c7_dx)))
    )
    metrics.append(
        _row("refraction_dt_absdiff_max_ns", _max_or_none(np.abs(rf["dt"] - c7_dt)))
    )
    # the tracer needs emission above the observation level; rays emitted below it are left out
    obs_m = float(atm.obslev_cm) / 100.0
    up = h_em > obs_m
    tr_dx = np.full(h_em.size, np.nan)
    tr_dt = np.full(h_em.size, np.nan)
    if np.any(up):
        tr_dx[up], tr_dt[up] = ref.snell_trace(
            atm.n1_spline, h_em[up], zen_rad[up], obs_m, step_m=1.0
        )
    metrics.append(
        _row("refraction_vs_raytracer_dx_max_m", _max_or_none(np.abs(rf["dx"] - tr_dx)))
    )
    metrics.append(
        _row(
            "refraction_vs_raytracer_dt_max_ns", _max_or_none(np.abs(rf["dt"] - tr_dt))
        )
    )
    metrics.append(
        _row("refraction_c7_vs_raytracer_dx_max_m", _max_or_none(np.abs(c7_dx - tr_dx)))
    )
    metrics.append(
        _row(
            "refraction_c7_vs_raytracer_dt_max_ns", _max_or_none(np.abs(c7_dt - tr_dt))
        )
    )
    metrics.append(_row("straight_offset_max_m", _max_or_none(np.abs(tr_dx))))
    series["refraction"] = {
        "h": h_em,
        "zenith": rf["zenith"],
        "c8_dx": rf["dx"],
        "c8_dt": rf["dt"],
        "c7_dx": c7_dx,
        "c7_dt": c7_dt,
        "ray_dx": tr_dx,
        "ray_dt": tr_dt,
    }
    return metrics, series


# --------------------------------------------------------------------------- plots


def _write_parquet(path: Path, rows: dict[str, list]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({k: pa.array(v) for k, v in rows.items()})
    pq.write_table(table, path)


def _long(rows: dict[str, list], panel: str, series: str, x, y) -> None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rows["panel"] += [panel] * x.size
    rows["series"] += [series] * x.size
    rows["x"] += x.tolist()
    rows["y"] += y.tolist()


def _new_rows() -> dict[str, list]:
    return {"panel": [], "series": [], "x": [], "y": []}


def make_plots(series: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def finish(fig, name: str, rows: dict[str, list]) -> None:
        png = plots / f"{name}.png"
        fig.tight_layout()
        fig.savefig(png, dpi=120)
        plt.close(fig)
        _write_parquet(plots / f"{name}.parquet", rows)
        written.extend([png, plots / f"{name}.parquet"])

    # n-1 (value, relative differences, bin-to-bin change)
    n1 = series["n1"]
    h_km = n1["h"] / 1000.0
    fig, ax = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    rows = _new_rows()
    ax[0].semilogy(h_km, n1["c8_tab"], label="C8 tabulated")
    ax[0].semilogy(h_km, n1["c8_refr"], "--", label="C8 refraction table")
    ax[0].semilogy(h_km, n1["c7"], ":", label="C7 port")
    ax[0].set_ylabel("n - 1")
    ax[0].legend()
    _long(rows, "value", "c8_tab", h_km, n1["c8_tab"])
    _long(rows, "value", "c8_refr", h_km, n1["c8_refr"])
    _long(rows, "value", "c7", h_km, n1["c7"])
    rel = series["n1_rel"]
    ax[1].plot(h_km, rel["c8_tab_vs_c7"], label="C8 tab vs C7")
    ax[1].plot(h_km, rel["c8_refr_vs_c7"], label="C8 refr vs C7")
    ax[1].set_ylabel("relative difference")
    ax[1].legend()
    _long(rows, "reldiff", "c8_tab_vs_c7", h_km, rel["c8_tab_vs_c7"])
    _long(rows, "reldiff", "c8_refr_vs_c7", h_km, rel["c8_refr_vs_c7"])
    step_c8 = np.diff(n1["c8_tab"]) / n1["c8_tab"][:-1]
    step_c7 = np.diff(n1["c7"]) / n1["c7"][:-1]
    hm = h_km[:-1]
    ax[2].plot(hm, step_c8, label="C8 tabulated")
    ax[2].plot(hm, step_c7, ":", label="C7 port")
    ax[2].set_ylabel("bin-to-bin relative change (1 m)")
    ax[2].set_xlabel("height [km]")
    ax[2].legend()
    _long(rows, "bin_change", "c8_tab", hm, step_c8)
    _long(rows, "bin_change", "c7", hm, step_c7)
    finish(fig, "n1_height", rows)

    # thickness X(h)
    x = series["x"]
    xh_km = x["h"] / 1000.0
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    rows = _new_rows()
    ax[0].semilogy(xh_km, x["x_c8"], label="C8")
    ax[0].semilogy(xh_km, x["x_table"], "--", label="table rho integral (C8 scheme)")
    _long(rows, "value", "c8", xh_km, x["x_c8"])
    _long(rows, "value", "table_rho_integral", xh_km, x["x_table"])
    ax[0].semilogy(xh_km, x["x_col"], ":", label="table X column")
    _long(rows, "value", "table_x_column", xh_km, x["x_col"])
    if x["x_fit5"] is not None:
        ax[0].semilogy(xh_km, x["x_fit5"], ":", label="C7 5-layer fit")
        _long(rows, "value", "c7_fit5", xh_km, x["x_fit5"])
    ax[0].set_ylabel("X [g/cm$^2$]")
    ax[0].legend()
    sel = x["x_sel"]
    ax[1].plot(
        xh_km[sel],
        x["x_c8"][sel] / x["x_table"][sel] - 1.0,
        label="C8 / table rho integral - 1",
    )
    _long(
        rows,
        "reldiff",
        "c8_vs_table",
        xh_km[sel],
        x["x_c8"][sel] / x["x_table"][sel] - 1.0,
    )
    if x["x_fit5"] is not None:
        fs = (x["h"] >= 2000.0) & (x["h"] <= 100000.0)
        ax[1].plot(
            xh_km[fs],
            x["x_c8"][fs] / x["x_fit5"][fs] - 1.0,
            ":",
            label="C8 / C7 fit5 - 1",
        )
        _long(
            rows,
            "reldiff",
            "c8_vs_fit5",
            xh_km[fs],
            x["x_c8"][fs] / x["x_fit5"][fs] - 1.0,
        )
    col_rel = x["x_col"][sel] / x["x_table"][sel] - 1.0
    ax[1].plot(xh_km[sel], col_rel, ":", label="table X column / rho integral - 1")
    _long(rows, "reldiff", "table_column_vs_integral", xh_km[sel], col_rel)
    ax[1].set_ylabel("relative difference")
    ax[1].set_xlabel("height [km]")
    ax[1].legend()
    finish(fig, "thickness_height", rows)

    # refraction offset and delay against height, for each zenith in the output
    rf = series["refraction"]
    zens = _zeniths(rf["zenith"])
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    rows = _new_rows()
    for zen in zens:
        m = np.isclose(rf["zenith"], zen)
        order = np.argsort(rf["h"][m])
        hh = rf["h"][m][order] / 1000.0
        lab = f"{zen:g} deg"
        for col, key_c8, key_c7, title, unit in (
            (0, "c8_dx", "c7_dx", "offset dx", "m"),
            (1, "c8_dt", "c7_dt", "delay dt", "ns"),
        ):
            c8v = rf[key_c8][m][order]
            c7v = rf[key_c7][m][order]
            ax[0, col].plot(hh, c8v, label=lab)
            ax[0, col].plot(hh, c7v, ":", color=ax[0, col].lines[-1].get_color())
            ax[1, col].plot(hh, c8v - c7v, label=lab)
            ax[0, col].set_ylabel(f"{title} [{unit}]")
            ax[1, col].set_ylabel(f"C8 - C7 [{unit}]")
            _long(rows, f"{title}_value", f"c8_{zen:g}", hh, c8v)
            _long(rows, f"{title}_value", f"c7_{zen:g}", hh, c7v)
            _long(rows, f"{title}_diff", f"{zen:g}", hh, c8v - c7v)
    for col in range(2):
        ax[1, col].set_xlabel("emission height [km]")
        ax[0, col].legend(title="zenith (solid C8, dotted C7)")
    finish(fig, "refraction_height", rows)

    # refraction against zenith, for each emission height in the output
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    rows = _new_rows()
    heights = sorted({round(float(v), 3) for v in rf["h"]})
    for hv in heights:
        m = np.isclose(rf["h"], hv)
        order = np.argsort(rf["zenith"][m])
        zz = rf["zenith"][m][order]
        lab = f"{hv / 1000.0:g} km"
        for col, key_c8, key_c7, title, unit in (
            (0, "c8_dx", "c7_dx", "offset dx", "m"),
            (1, "c8_dt", "c7_dt", "delay dt", "ns"),
        ):
            c8v = rf[key_c8][m][order]
            c7v = rf[key_c7][m][order]
            ax[0, col].plot(zz, c8v, label=lab)
            ax[0, col].plot(zz, c7v, ":", color=ax[0, col].lines[-1].get_color())
            ax[1, col].plot(zz, c8v - c7v, label=lab)
            ax[0, col].set_ylabel(f"{title} [{unit}]")
            ax[1, col].set_ylabel(f"C8 - C7 [{unit}]")
            _long(rows, f"{title}_value", f"c8_{hv / 1000.0:g}km", zz, c8v)
            _long(rows, f"{title}_value", f"c7_{hv / 1000.0:g}km", zz, c7v)
            _long(rows, f"{title}_diff", f"{hv / 1000.0:g}km", zz, c8v - c7v)
    for col in range(2):
        ax[1, col].set_xlabel("zenith [deg]")
        ax[0, col].legend(title="emission height (solid C8, dotted C7)")
    finish(fig, "refraction_zenith", rows)

    # slant depth against height, planar and spherical, with the C8 value
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    rows = _new_rows()
    for zen, d in series["slant"].items():
        hk = d["h"] / 1000.0
        ax[0].plot(hk, d["c8"], label=f"C8 {zen:g} deg")
        ax[0].plot(hk, d["planar"], ":", color=ax[0].lines[-1].get_color())
        ax[1].plot(
            hk, d["c8"] / d["spherical"] - 1.0, label=f"C8 / spherical - 1, {zen:g} deg"
        )
        ax[1].plot(
            hk,
            d["planar"] / d["spherical"] - 1.0,
            ":",
            color=ax[1].lines[-1].get_color(),
        )
        _long(rows, "value", f"c8_{zen:g}", hk, d["c8"])
        _long(rows, "value", f"planar_{zen:g}", hk, d["planar"])
        _long(rows, "value", f"spherical_{zen:g}", hk, d["spherical"])
        _long(rows, "reldiff", f"c8_vs_sph_{zen:g}", hk, d["c8"] / d["spherical"] - 1.0)
        _long(
            rows,
            "reldiff",
            f"planar_vs_sph_{zen:g}",
            hk,
            d["planar"] / d["spherical"] - 1.0,
        )
    ax[0].set_yscale("log")
    ax[0].set_ylabel("slant depth [g/cm$^2$]")
    ax[1].set_ylabel("relative difference")
    ax[1].set_xlabel("height [km]")
    ax[0].legend()
    finish(fig, "slant_height", rows)

    return written


# --------------------------------------------------------------------------- main


def _fit5_from_log(path: str | None) -> ref.Fit5 | None:
    if not path:
        return None
    return ref.parse_fit5_log(path)


def run(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile = ref.read_atmprof(args.atmprof)
    atm = ref.C7Atmosphere(profile, float(args.obslev))
    fit5 = _fit5_from_log(args.c7_log)
    c8 = _load_c8(Path(args.c8_dir))
    thinned = _load_thinned(Path(args.thinned_c8_dir)) if args.thinned_c8_dir else None
    metrics, series = compute_metrics(
        c8, profile, atm, fit5, thinned, float(args.obslev)
    )
    plots = make_plots(series, out)
    result = {
        "metrics": metrics,
        "inputs": {
            "c8_dir": str(args.c8_dir),
            "atmprof": str(args.atmprof),
            "atmprof_levels": int(profile.alt_km.size),
            "atmprof_dropped_levels": profile.dropped_levels,
            "obslev_m": float(args.obslev),
            "c7_log": args.c7_log,
            "thinned_c8_dir": args.thinned_c8_dir,
        },
        "gated": GATED,
        "plots": [str(p) for p in plots],
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="c8val atmosphere", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--c8-dir", required=True, type=Path)
    parser.add_argument("--atmprof", required=True, type=Path)
    parser.add_argument(
        "--obslev", required=True, type=float, help="observation level [m]"
    )
    parser.add_argument(
        "--c7-log", default=None, help="CORSIKA7 run log with the 5-layer fit"
    )
    parser.add_argument("--thinned-c8-dir", default=None, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    result = run(args)
    for row in result["metrics"]:
        print(
            f"{row['metric']}\t{json.dumps(row['bin'], sort_keys=True)}\t{row['value']}"
        )
    print(f"{args.out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
