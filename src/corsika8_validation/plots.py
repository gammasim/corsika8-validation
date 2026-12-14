"""Plots of case metrics and light-pool tables: ``c8val plot``.

CLI: ``c8val plot --case CASE --metrics METRICS... [--lightpool PARQUET...] --out DIR``
or ``c8val plot --case CASE --overlay LABEL=METRICS... --out DIR`` for one overlay figure of
several runs (C8/C7 density and time-rms ratios against shower-plane r).
(also ``python -m corsika8_validation.plots ...``).

Each figure is a PNG plus a Parquet file with the plotted series (long format: panel, series,
x_lo, x_hi, value, lo, hi). Inputs:

* ``--metrics``: metrics.json files (compare.py and lightpool.py). Shower cases give the
  radial ratio/difference plots (density ratio, t_mean_diff, t_rms_ratio). ``lp_`` metrics give
  the light-pool radial plots: values for C7 and C8 in the top panel (with 95 % bands), the
  ratio (C8/C7) or difference (C8 - C7) below, the tolerance band from the case gates shaded;
  azimuthal profiles at fixed ground r.
* ``--lightpool``: merged lightpool.parquet paths (a sibling lightpool_hists.parquet is used
  when present). Gives the 2D ground maps (grid or ring layouts) and the distributions of arrival
  time and angle in selected ground-r bins (``analysis.lightpool.hist_r_ranges_m``).

Colours: C7 blue and C8 orange (categorical slots 1 and 2 of the reference palette), tolerance
bands neutral grey, diverging maps blue - gray - red, sequential maps blue.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

C7_COLOR = "#2a78d6"
C8_COLOR = "#eb6834"
TOL_COLOR = "#8c8a83"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3de"
SEQ_STEPS = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
DIV_LOW, DIV_MID, DIV_HIGH = "#2a78d6", "#f0efec", "#e34948"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    seq = LinearSegmentedColormap.from_list("seq", SEQ_STEPS)
    div = LinearSegmentedColormap.from_list("div", [DIV_LOW, DIV_MID, DIV_HIGH])
    return plt, seq, div


# ---- metric access -----------------------------------------------------------------
def load_metrics(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        rows += (
            data["metrics"] if isinstance(data, dict) and "metrics" in data else data
        )
    return rows


def _f(x: Any) -> float:
    return float("nan") if x is None else float(x)


def radial_series(metrics: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """Rows of one metric in the radial (shower-plane or ground) bins, sorted by r."""
    rows = [
        r
        for r in metrics
        if r.get("metric") == name
        and r.get("bin", {}).get("r_lo_m") is not None
        and r["bin"].get("az_lo_deg", 0.0) == 0.0
        and r["bin"].get("az_hi_deg", 360.0) == 360.0
    ]
    rows.sort(key=lambda r: r["bin"]["r_lo_m"])
    return rows


def azimuth_series(
    metrics: list[dict[str, Any]], name: str, r_lo: float, r_hi: float
) -> list[dict[str, Any]]:
    rows = [
        r
        for r in metrics
        if r.get("metric") == name
        and r.get("bin", {}).get("r_lo_m") == r_lo
        and r["bin"].get("r_hi_m") == r_hi
    ]
    rows.sort(key=lambda r: r["bin"]["az_lo_deg"])
    return rows


def gate_spans(case: dict[str, Any], metric: str, x_max: float) -> list[tuple]:
    """(x0, x1, tlo, thi) tolerance spans of the case gates on ``metric``."""
    spans = []
    for g in case.get("gates", []):
        if g.get("metric") != metric or g.get("kind") not in ("ratio", "difference"):
            continue
        tol = float(g["tol"])
        tlo, thi = (1 - tol, 1 + tol) if g["kind"] == "ratio" else (-tol, tol)
        sel = g.get("select", {})
        x0, x1 = 0.0, x_max
        if "r_max_m" in sel:
            x1 = min(x1, float(sel["r_max_m"]))
        if "r_min_m" in sel:
            x0 = max(x0, float(sel["r_min_m"]))
        if x1 > x0:
            spans.append((x0, x1, tlo, thi))
    return spans


def _series_rows(figure: str, panel: str, series: str, edges_lo, edges_hi, val, lo, hi):
    return [
        {
            "figure": figure,
            "panel": panel,
            "series": series,
            "x_lo": float(a),
            "x_hi": float(b),
            "value": _f(v),
            "lo": _f(l),
            "hi": _f(h),
        }
        for a, b, v, l, h in zip(edges_lo, edges_hi, val, lo, hi)
    ]


def write_series(path: Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = ["figure", "panel", "series", "x_lo", "x_hi", "value", "lo", "hi"]
    table = pa.table(
        {
            c: pa.array(
                [r[c] for r in rows],
                type=pa.string()
                if c in ("figure", "panel", "series")
                else pa.float64(),
            )
            for c in cols
        }
    )
    pq.write_table(table, path)


# ---- radial figures -------------------------------------------------------------------
def radial_figure(
    out: Path,
    stem: str,
    title: str,
    x_edges: list[tuple[float, float]],
    xlabel: str,
    *,
    delta: tuple[np.ndarray, np.ndarray, np.ndarray],
    delta_kind: str,
    delta_label: str,
    spans: list[tuple] | None = None,
    values: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    value_label: str = "",
    log_values: bool = False,
) -> list[Path]:
    """Value panel (optional, C7 and C8 with bands) above a ratio or difference panel."""
    plt, _, _ = _pyplot()
    x = np.array([(a + b) / 2 for a, b in x_edges])
    xl = np.array([a for a, _ in x_edges])
    xh = np.array([b for _, b in x_edges])
    nrows = 2 if values else 1
    fig, axes = plt.subplots(
        nrows,
        1,
        figsize=(6.4, 4.2 if values else 2.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1] if values else [1]},
        squeeze=False,
    )
    axes = axes[:, 0]
    rows: list[dict[str, Any]] = []
    ax_d = axes[-1]
    if values:
        ax_v = axes[0]
        for name, color in (("c7", C7_COLOR), ("c8", C8_COLOR)):
            v, lo, hi = values[name]
            ax_v.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
            ax_v.plot(x, v, "o-", color=color, ms=3.5, lw=1.4, label=name.upper())
            rows += _series_rows(stem, "values", name.upper(), xl, xh, v, lo, hi)
        ax_v.set_ylabel(value_label)
        if log_values:
            ax_v.set_yscale("log")
        ax_v.legend(frameon=False, fontsize=8)
        ax_v.set_title(title, loc="left", fontsize=10, color=TEXT)
    else:
        ax_d.set_title(title, loc="left", fontsize=10, color=TEXT)
    v, lo, hi = delta
    for x0, x1, tlo, thi in spans or []:
        ax_d.fill_between([x0, x1], tlo, thi, color=TOL_COLOR, alpha=0.22, linewidth=0)
    ax_d.axhline(1.0 if delta_kind == "ratio" else 0.0, color=MUTED, lw=0.8)
    ax_d.fill_between(x, lo, hi, color=TEXT, alpha=0.12, linewidth=0)
    ax_d.plot(x, v, "o-", color=TEXT, ms=3.5, lw=1.4)
    ax_d.set_ylabel(delta_label)
    ax_d.set_xlabel(xlabel)
    rows += _series_rows(stem, "delta", delta_kind, xl, xh, v, lo, hi)
    fig.tight_layout()
    png = out / f"{stem}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    write_series(out / f"{stem}.parquet", rows)
    return [png, out / f"{stem}.parquet"]


def _bins_of(series: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return [(r["bin"]["r_lo_m"], r["bin"]["r_hi_m"]) for r in series]


def _arrays(series: list[dict[str, Any]]):
    return (
        np.array([_f(r["value"]) for r in series]),
        np.array([_f(r["lo"]) for r in series]),
        np.array([_f(r["hi"]) for r in series]),
    )


def shower_plots(metrics, case, out: Path) -> list[Path]:
    """Shower-case radial ratio/difference plots (density, t_mean, t_rms) from compare metrics."""
    made: list[Path] = []
    specs = [
        (
            "density_ratio",
            "shower-density-ratio",
            "C8 / C7 density",
            "ratio",
            "density ratio",
        ),
        (
            "t_mean_diff_ns",
            "shower-t-mean-diff",
            "C8 - C7 mean time",
            "difference",
            "dt [ns]",
        ),
        ("t_rms_ratio", "shower-t-rms-ratio", "C8 / C7 time rms", "ratio", "rms ratio"),
    ]
    for metric, stem, title, kind, label in specs:
        series = radial_series(metrics, metric)
        if not series:
            continue
        bins = _bins_of(series)
        spans = gate_spans(case, metric, max(b for _, b in bins))
        made += radial_figure(
            out,
            stem,
            f"{case['id']}: {title}",
            bins,
            "shower-plane distance r [m]",
            delta=_arrays(series),
            delta_kind=kind,
            delta_label=label,
            spans=spans,
        )
    return made


LP_PANELS = [
    # stem, title, per-code value metric prefix, delta metric, kind, label, value label, log
    (
        "lp-density",
        "photon density, shower plane",
        "lp_density",
        "lp_density_ratio",
        "ratio",
        "C8 / C7",
        "photons / m$^2$",
        True,
    ),
    (
        "lp-density-ground",
        "photon density, ground",
        "lp_density_ground",
        "lp_density_ratio_ground",
        "ratio",
        "C8 / C7",
        "photons / m$^2$",
        True,
    ),
    (
        "lp-t-mean",
        "mean arrival time",
        "lp_t_mean",
        "lp_t_mean_diff_ns",
        "difference",
        "C8 - C7 [ns]",
        "t mean [ns]",
        False,
    ),
    (
        "lp-t-rms",
        "arrival time RMS",
        "lp_t_rms",
        "lp_t_rms_ratio",
        "ratio",
        "C8 / C7",
        "t rms [ns]",
        False,
    ),
    (
        "lp-angle-mean",
        "mean angle to axis",
        "lp_angle_mean",
        "lp_angle_mean_diff_deg",
        "difference",
        "C8 - C7 [deg]",
        "angle [deg]",
        False,
    ),
    (
        "lp-angle-width68",
        "68 % angle width",
        "lp_angle_width68",
        "lp_angle_width68_ratio",
        "ratio",
        "C8 / C7",
        "width68 [deg]",
        False,
    ),
    (
        "lp-emission-height",
        "mean emission height",
        "lp_emission_height",
        "lp_emission_height_diff_m",
        "difference",
        "C8 - C7 [m]",
        "height [m]",
        False,
    ),
]


def lightpool_radial_plots(metrics, case, out: Path) -> list[Path]:
    made: list[Path] = []
    for stem, title, prefix, delta_name, kind, label, vlabel, logy in LP_PANELS:
        is_ground = "ground" in stem
        base = "lp_density_ground" if is_ground else prefix
        series = radial_series(metrics, delta_name)
        if not series:
            continue
        bins = _bins_of(series)
        s7 = radial_series(metrics, f"{base}_c7")
        s8 = radial_series(metrics, f"{base}_c8")
        values = None
        if s7 and s8:
            values = {"c7": _arrays(s7), "c8": _arrays(s8)}
        spans = gate_spans(case, delta_name, max(b for _, b in bins))
        made += radial_figure(
            out,
            stem,
            f"{case['id']}: {title}",
            bins,
            "ground distance r [m]" if is_ground else "shower-plane distance r [m]",
            delta=_arrays(series),
            delta_kind=kind,
            delta_label=label,
            spans=spans,
            values=values,
            value_label=vlabel,
            log_values=logy,
        )
    return made


def azimuth_plots(metrics, case, out: Path) -> list[Path]:
    made: list[Path] = []
    ranges = sorted(
        {
            (r["bin"]["r_lo_m"], r["bin"]["r_hi_m"])
            for r in metrics
            if r.get("metric") == "lp_density_ratio_az"
        }
    )
    for rlo, rhi in ranges:
        ratio = azimuth_series(metrics, "lp_density_ratio_az", rlo, rhi)
        dt = azimuth_series(metrics, "lp_t_mean_diff_az_ns", rlo, rhi)
        if not ratio or not dt:
            continue
        az = [(r["bin"]["az_lo_deg"], r["bin"]["az_hi_deg"]) for r in ratio]
        plt, _, _ = _pyplot()
        stem = f"lp-azimuth-r{rlo:g}-{rhi:g}"
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(6.4, 6.0),
            sharex=True,
            gridspec_kw={"height_ratios": [2, 1, 1]},
        )
        x = np.array([(a + b) / 2 for a, b in az])
        xl = np.array([a for a, _ in az])
        xh = np.array([b for _, b in az])
        rows: list[dict[str, Any]] = []
        for name, color in (("c7", C7_COLOR), ("c8", C8_COLOR)):
            s = azimuth_series(metrics, f"lp_density_az_{name}", rlo, rhi)
            if s:
                v, lo, hi = _arrays(s)
                axes[0].fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
                axes[0].plot(x, v, "o-", color=color, ms=3, lw=1.2, label=name.upper())
                rows += _series_rows(stem, "density", name.upper(), xl, xh, v, lo, hi)
        axes[0].set_ylabel("photons / m$^2$")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].set_title(
            f"{case['id']}: azimuthal profile, ground r {rlo:g}-{rhi:g} m",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
        v, lo, hi = _arrays(ratio)
        axes[1].axhline(1.0, color=MUTED, lw=0.8)
        axes[1].fill_between(x, lo, hi, color=TEXT, alpha=0.12, linewidth=0)
        axes[1].plot(x, v, "o-", color=TEXT, ms=3, lw=1.2)
        axes[1].set_ylabel("C8 / C7")
        rows += _series_rows(stem, "ratio", "density", xl, xh, v, lo, hi)
        v, lo, hi = _arrays(dt)
        axes[2].axhline(0.0, color=MUTED, lw=0.8)
        axes[2].fill_between(x, lo, hi, color=TEXT, alpha=0.12, linewidth=0)
        axes[2].plot(x, v, "o-", color=TEXT, ms=3, lw=1.2)
        axes[2].set_ylabel("C8 - C7 [ns]")
        axes[2].set_xlabel("azimuth from north [deg]")
        rows += _series_rows(stem, "difference", "t_mean", xl, xh, v, lo, hi)
        fig.tight_layout()
        png = out / f"{stem}.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        write_series(out / f"{stem}.parquet", rows)
        made += [png, out / f"{stem}.parquet"]
    return made


# ---- overlay of several runs ------------------------------------------------------------
OVERLAY_PANELS = [
    ("lp_density_ratio", "C8 / C7 density"),
    ("lp_t_rms_ratio", "C8 / C7 time rms"),
]
OVERLAY_COLORS = ["#0b0b0b", "#0d366b", "#3987e5", "#86b6ef", "#e34948", "#b07d00"]


def overlay_plots(
    curves: list[tuple[str, list[dict[str, Any]]]],
    case: dict[str, Any],
    out: Path,
    stem: str = "deflection-overlay",
    title: str = "",
) -> list[Path]:
    """Radial C8/C7 ratios of several runs in one figure (one panel per metric).

    ``curves`` holds (label, metrics) per run. The first run is the reference and is drawn
    dashed. Each line has its 95 % bootstrap band; the tolerance band of the gates of ``case``
    (the reference case) is shaded. Writes ``<stem>.png`` and ``<stem>.parquet``.
    """
    plt, _, _ = _pyplot()
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(OVERLAY_PANELS), 1, figsize=(6.4, 4.8), sharex=True, squeeze=False
    )
    axes = axes[:, 0]
    rows: list[dict[str, Any]] = []
    for ax, (metric, label) in zip(axes, OVERLAY_PANELS):
        xmax = 0.0
        for i, (name, metrics) in enumerate(curves):
            series = radial_series(metrics, metric)
            if not series:
                continue
            bins = _bins_of(series)
            xmax = max(xmax, max(b for _, b in bins))
            x = np.array([(a + b) / 2 for a, b in bins])
            xl = np.array([a for a, _ in bins])
            xh = np.array([b for _, b in bins])
            v, lo, hi = _arrays(series)
            color = OVERLAY_COLORS[i % len(OVERLAY_COLORS)]
            ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
            ax.plot(
                x,
                v,
                "--o" if i == 0 else "-o",
                color=color,
                ms=3,
                lw=1.2,
                label=name,
            )
            rows += _series_rows(stem, metric, name, xl, xh, v, lo, hi)
        if xmax > 0:
            for x0, x1, tlo, thi in gate_spans(case, metric, xmax):
                ax.fill_between(
                    [x0, x1], tlo, thi, color=TOL_COLOR, alpha=0.22, linewidth=0
                )
        ax.axhline(1.0, color=MUTED, lw=0.8)
        ax.set_ylabel(label)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[0].set_title(
        title or f"{case['id']}: C8/C7 ratios against the deflection cap",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    axes[-1].set_xlabel("shower-plane distance r [m]")
    fig.tight_layout()
    png = out / f"{stem}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    write_series(out / f"{stem}.parquet", rows)
    return [png, out / f"{stem}.parquet"]


# ---- 2D maps ----------------------------------------------------------------------------
def _position_maps(tables: dict[str, dict[str, np.ndarray]]):
    """Per ground position (gx, gy): mean density, photon-weighted mean time and angle per code."""
    keys = {}
    for code, t in tables.items():
        for x, y in zip(np.round(t["gx"], 3), np.round(t["gy"], 3)):
            keys.setdefault((float(x), float(y)), len(keys))
    pos = np.array(list(keys.keys()))
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, t in tables.items():
        idx = np.array(
            [
                keys[(float(x), float(y))]
                for x, y in zip(np.round(t["gx"], 3), np.round(t["gy"], 3))
            ]
        )
        n = len(keys)
        cnt = np.bincount(idx, minlength=n).astype(float)
        dens = np.bincount(idx, weights=t["density"], minlength=n) / np.where(
            cnt > 0, cnt, np.nan
        )
        ok = t["valid"]
        ph = np.bincount(idx[ok], weights=t["photons"][ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            tm = (
                np.bincount(
                    idx[ok], weights=(t["photons"] * t["t_mean"])[ok], minlength=n
                )
                / ph
            )
            am = (
                np.bincount(idx[ok], weights=(t["photons"] * t["ang"])[ok], minlength=n)
                / ph
            )
        out[code] = {"density": dens, "t_mean": tm, "angle": am}
    return pos, out


def ground_maps(
    tables: dict[str, dict[str, np.ndarray]], case, out: Path
) -> list[Path]:
    """2D maps: C7 next to the C8/C7 density ratio, the delta mean time and the delta mean angle."""
    if "c7" not in tables or "c8" not in tables:
        return []
    plt, seq, div = _pyplot()
    from matplotlib.colors import Normalize, TwoSlopeNorm

    pos, m = _position_maps(tables)
    gx, gy = pos[:, 0], pos[:, 1]
    extent = max(float(np.ptp(gx)), float(np.ptp(gy)), 1.0)
    side = (
        0.9 * _spacing(gx, gy) / extent * 300.0
    )  # marker side in points (panel ~300 pt)
    ratio = m["c8"]["density"] / m["c7"]["density"]
    dt = m["c8"]["t_mean"] - m["c7"]["t_mean"]
    da = m["c8"]["angle"] - m["c7"]["angle"]
    panels = [
        (
            "C7 photon density [m$^{-2}$]",
            m["c7"]["density"],
            "C8 / C7 density",
            ratio,
            True,
        ),
        ("C7 mean time [ns]", m["c7"]["t_mean"], "C8 - C7 mean time [ns]", dt, False),
        (
            "C7 mean angle to axis [deg]",
            m["c7"]["angle"],
            "C8 - C7 mean angle [deg]",
            da,
            False,
        ),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 12.0))
    for i, (t_left, left, t_right, right, is_ratio) in enumerate(panels):
        for j, (vals, title, cmap, norm) in enumerate(
            (
                (left, t_left, seq, Normalize(np.nanmin(left), np.nanmax(left))),
                (
                    right,
                    t_right,
                    div,
                    TwoSlopeNorm(
                        vcenter=1.0,
                        vmin=min(0.5, np.nanmin(right)),
                        vmax=max(1.5, np.nanmax(right)),
                    )
                    if is_ratio
                    else TwoSlopeNorm(
                        vcenter=0.0,
                        vmin=min(-1e-9, np.nanmin(right)),
                        vmax=max(1e-9, np.nanmax(right)),
                    ),
                ),
            )
        ):
            ax = axes[i, j]
            sc = ax.scatter(
                gx,
                gy,
                c=vals,
                cmap=cmap,
                norm=norm,
                marker="s",
                s=side**2,
                linewidths=0,
            )
            pad = max(_spacing(gx, gy), 1.0)
            ax.set_xlim(gx.min() - pad, gx.max() + pad)
            ax.set_ylim(gy.min() - pad, gy.max() + pad)
            if np.ptp(gx) > 0 and np.ptp(gy) > 0:
                ax.set_aspect("equal")
            ax.set_title(title, loc="left", fontsize=9, color=TEXT)
            ax.set_xlabel("x north [m]")
            ax.set_ylabel("y west [m]")
            fig.colorbar(sc, ax=ax, shrink=0.85)
    fig.tight_layout()
    png = out / "ground-maps.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "gx_m": gx,
            "gy_m": gy,
            "c7_density_m2": m["c7"]["density"],
            "c8_density_m2": m["c8"]["density"],
            "density_ratio": ratio,
            "c7_t_mean_ns": m["c7"]["t_mean"],
            "delta_t_mean_ns": dt,
            "c7_angle_deg": m["c7"]["angle"],
            "delta_angle_deg": da,
        }
    )
    pq.write_table(table, out / "ground-maps.parquet")
    return [png, out / "ground-maps.parquet"]


def _spacing(gx: np.ndarray, gy: np.ndarray) -> float:
    d = []
    for arr in (np.unique(np.round(gx, 3)), np.unique(np.round(gy, 3))):
        if arr.size > 1:
            d.append(float(np.min(np.diff(arr))))
    return min(d) if d else 10.0


# ---- distributions ----------------------------------------------------------------------
def distribution_plots(hists: dict[str, np.ndarray], case, out: Path) -> list[Path]:
    """Normalised arrival time and angle distributions per code in selected ground-r bins."""
    from .lightpool import lp_config

    plt, _, _ = _pyplot()
    cfg = lp_config(case)
    ranges = cfg["hist_r_ranges_m"]
    made: list[Path] = []
    for quantity, label, stem in (
        ("time_ns", "arrival time relative to plane [ns]", "lp-time-distributions"),
        ("angle_axis_deg", "angle to shower axis [deg]", "lp-angle-distributions"),
    ):
        fig, axes = plt.subplots(
            len(ranges), 1, figsize=(6.4, 2.2 * len(ranges)), sharex=True, squeeze=False
        )
        rows: list[dict[str, Any]] = []
        for ax, (rlo, rhi) in zip(axes[:, 0], ranges):
            for code, color in (("c7", C7_COLOR), ("c8", C8_COLOR)):
                sel = (hists["code"] == code) & (hists["quantity"] == quantity)
                rg = np.hypot(hists["gx"], hists["gy"])
                sel &= (rg >= rlo) & (rg < rhi)
                if not np.any(sel):
                    continue
                edges_lo = np.unique(hists["bin_lo"][sel])
                edges_hi = edges_lo + (
                    hists["bin_hi"][sel][0] - hists["bin_lo"][sel][0]
                )
                counts = np.bincount(
                    np.searchsorted(edges_lo, hists["bin_lo"][sel]),
                    weights=hists["count"][sel],
                    minlength=edges_lo.size,
                )
                width = edges_hi - edges_lo
                dens = counts / max(counts.sum(), 1e-300) / width
                ax.step(
                    np.append(edges_lo, edges_hi[-1]),
                    np.append(dens, dens[-1]),
                    where="post",
                    color=color,
                    lw=1.4,
                    label=code.upper(),
                )
                rows += _series_rows(
                    stem,
                    f"r {rlo:g}-{rhi:g}",
                    code.upper(),
                    edges_lo,
                    edges_hi,
                    dens,
                    np.full(dens.size, np.nan),
                    np.full(dens.size, np.nan),
                )
            ax.set_ylabel(f"ground r {rlo:g}-{rhi:g} m", fontsize=8)
            ax.legend(frameon=False, fontsize=8)
        axes[-1, 0].set_xlabel(label)
        axes[0, 0].set_title(
            f"{case['id']}: {quantity} distributions (normalised)",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
        fig.tight_layout()
        png = out / f"{stem}.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        write_series(out / f"{stem}.parquet", rows)
        made += [png, out / f"{stem}.parquet"]
    return made


# ---- loading of light-pool tables -----------------------------------------------------
def load_lightpool_tables(paths: Sequence[str | Path]):
    import pyarrow.parquet as pq

    cols = [
        "code",
        "gx_m",
        "gy_m",
        "photons",
        "density_m2",
        "t_mean_ns",
        "angle_axis_mean_deg",
        "t_rms_ns",
    ]
    tables: dict[str, dict[str, np.ndarray]] = {}
    hist_parts: list[dict[str, np.ndarray]] = []
    for p in paths:
        p = Path(p)
        t = pq.read_table(str(p), columns=cols).to_pydict()
        codes = np.array(t["code"])
        for code in np.unique(codes):
            m = codes == code
            d = {
                "gx": np.array(t["gx_m"])[m],
                "gy": np.array(t["gy_m"])[m],
                "photons": np.array(t["photons"])[m],
                "density": np.array(t["density_m2"])[m],
                "t_mean": np.array(t["t_mean_ns"])[m],
                "ang": np.array(t["angle_axis_mean_deg"])[m],
            }
            d["valid"] = (
                (d["photons"] > 0) & np.isfinite(d["t_mean"]) & np.isfinite(d["ang"])
            )
            d["t_mean"] = np.where(d["valid"], d["t_mean"], 0.0)
            d["ang"] = np.where(d["valid"], d["ang"], 0.0)
            prev = tables.get(str(code))
            if prev is None:
                tables[str(code)] = d
            else:
                tables[str(code)] = {k: np.concatenate([prev[k], d[k]]) for k in d}
        hp = p.with_name("lightpool_hists.parquet")
        if hp.exists():
            h = pq.read_table(str(hp)).to_pydict()
            hist_parts.append(
                {
                    "code": np.array(h["code"]),
                    "gx": np.array(h["gx_m"]),
                    "gy": np.array(h["gy_m"]),
                    "quantity": np.array(h["quantity"]),
                    "bin_lo": np.array(h["bin_lo"]),
                    "bin_hi": np.array(h["bin_hi"]),
                    "count": np.array(h["count"]),
                }
            )
    hists = None
    if hist_parts:
        hists = {k: np.concatenate([h[k] for h in hist_parts]) for k in hist_parts[0]}
    return tables, hists


# ---- CLI ----------------------------------------------------------------------------------
def make_plots(
    case: dict[str, Any],
    metrics: list[dict[str, Any]],
    out: Path,
    lightpool_paths: Sequence[str | Path] = (),
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    made = shower_plots(metrics, case, out)
    made += lightpool_radial_plots(metrics, case, out)
    made += azimuth_plots(metrics, case, out)
    if lightpool_paths:
        tables, hists = load_lightpool_tables(lightpool_paths)
        made += ground_maps(tables, case, out)
        if hists is not None:
            made += distribution_plots(hists, case, out)
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="c8val plot", description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, help="case file or case id")
    ap.add_argument("--metrics", nargs="+", type=Path, default=[])
    ap.add_argument("--lightpool", nargs="*", type=Path, default=[])
    ap.add_argument(
        "--overlay",
        nargs="+",
        default=[],
        metavar="LABEL=METRICS",
        help="runs for one overlay figure; the first is the reference (dashed)",
    )
    ap.add_argument("--overlay-stem", default="deflection-overlay")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if not args.metrics and not args.overlay:
        ap.error("give --metrics, --overlay or both")
    if Path(args.case).is_file():
        case = json.loads(Path(args.case).read_text())
    else:
        from .cards import find_case

        repo = Path(__file__).resolve().parents[2]
        case = json.loads(find_case(args.case, repo / "cases").read_text())
    made: list[Path] = []
    if args.metrics:
        metrics = load_metrics(args.metrics)
        made = make_plots(case, metrics, args.out, args.lightpool)
    if args.overlay:
        curves = []
        for item in args.overlay:
            label, sep, path = item.partition("=")
            if not sep or not label or not path:
                ap.error(f"--overlay needs LABEL=METRICS, got {item!r}")
            curves.append((label, load_metrics([path])))
        made += overlay_plots(curves, case, args.out, stem=args.overlay_stem)
    for p in made:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
