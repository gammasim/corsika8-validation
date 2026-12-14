"""Controlled-track checks of stage 2b (validation plan section 2b).

Subcommands (``c8val tracks SUBCOMMAND``, or ``main(argv)``):

* ``synth``           synthetic yield/threshold segment table (e+-, mu+-, p at 2, 10, 20 km)
* ``split``           one physical track cut into N equal segments (segment tables)
* ``compare-yield``   emission table against analytic Frank-Tamm (yield and cos theta_c)
* ``compare-split``   total yield and ground ring radius against the split count
* ``track-lengths``   photon-weighted path-length histograms, C7 against C8
* ``filter-identity`` hits with cone filter on and off must be identical
* ``full-replay``     C7 dump showers through the C8 emitter against the C7 IACT output

Exit codes follow design.md: 0 success, 2 error, 3 BLOCKED (missing input file).
Metrics are written as a JSON list of ``{metric, bin, value, lo, hi}`` rows.

Units: m, ns, GeV. Segment tables and emission tables as in segments.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import frank_tamm as ft
from .gates import DEFAULT_BOOTSTRAP, DEFAULT_SEED, bootstrap_interval
from .segments import (
    FLAG_SYNTHETIC,
    GENERATOR,
    Segment,
    make_meta,
    read_emission_table,
    read_segment_table,
    sha256_file,
    write_segment_table,
)
from .synthetic import PARTICLES

C_M_PER_NS = 0.299792458
YIELD_TOL = 1e-4
AWAY_FACTOR = 10.0
SPLITS_DEFAULT = (1, 2, 10, 100)
PATH_DEFAULT_M = 0.1
OBS_LEVEL_SYNTH_M = 0.0


class Blocked(Exception):
    """A required input file is missing (exit code 3)."""


# --------------------------------------------------------------------------- helpers


def _require(paths: Sequence[str | Path]) -> None:
    missing = [str(p) for p in paths if p is None or not Path(p).exists()]
    if missing:
        raise Blocked("missing input(s): " + ", ".join(missing))


def _write_metrics(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")


def _row(
    metric: str,
    value: float | None,
    bin_: dict[str, Any] | None = None,
    lo=None,
    hi=None,
):
    v = None if value is None or not math.isfinite(value) else float(value)
    row: dict[str, Any] = {"metric": metric, "bin": dict(bin_ or {}), "value": v}
    if lo is not None:
        row["lo"] = float(lo)
    if hi is not None:
        row["hi"] = float(hi)
    return row


def _atmosphere_meta(atmprof: str | Path) -> dict[str, Any]:
    return {
        "file": str(atmprof),
        "sha256": sha256_file(atmprof),
        "description": "atmprof column 4 (n-1), log-linear in altitude",
    }


def _mass_charge(particle: str) -> tuple[int, int, float]:
    pdg, charge, mass = PARTICLES[particle]
    return pdg, charge, mass


# ----------------------------------------------------------------- straight tracks


def straight_segments(
    event_id: int,
    track_id: int,
    particle: str,
    energy_gev: float,
    start_m: tuple[float, float, float],
    direction: tuple[float, float, float],
    path_total_m: float,
    n_split: int,
    profile: ft.IndexProfile,
    t0_ns: float = 0.0,
) -> list[Segment]:
    """Straight track of constant energy cut into n_split equal segments (flag 4).

    `direction` is the unit mean direction (ux, uy, uz) with uz < 0 for downward tracks.
    n0/n1 come from the atmprof table at the segment end points.
    """
    pdg, charge, mass = _mass_charge(particle)
    ux, uy, uz = direction
    norm = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / norm, uy / norm, uz / norm
    beta = ft.beta_from_energy(energy_gev, mass)
    length = path_total_m / n_split
    out: list[Segment] = []
    t = t0_ns
    for k in range(n_split):
        p0 = [start_m[i] + k * length * d for i, d in enumerate((ux, uy, uz))]
        p1 = [start_m[i] + (k + 1) * length * d for i, d in enumerate((ux, uy, uz))]
        dt = length / (beta * C_M_PER_NS)
        out.append(
            Segment(
                event_id=event_id,
                track_id=track_id,
                segment=k,
                pdg=pdg,
                charge=charge,
                mass_gev=mass,
                x0=p0[0],
                y0=p0[1],
                z0=p0[2],
                x1=p1[0],
                y1=p1[1],
                z1=p1[2],
                ux=ux,
                uy=uy,
                uz=uz,
                e0=energy_gev,
                e1=energy_gev,
                t0=t,
                t1=t + dt,
                path_length=length,
                weight=1.0,
                n0=profile.n(p0[2]),
                n1=profile.n(p1[2]),
                flags=FLAG_SYNTHETIC,
            )
        )
        t += dt
    return out


def _synth_meta(atmprof: str | Path, description: str, obs_m: float) -> dict[str, Any]:
    return make_meta(
        generator=GENERATOR,
        source={
            "file": None,
            "sha256": None,
            "code_revision": None,
            "description": description,
        },
        atmosphere=_atmosphere_meta(atmprof),
        time_zero="t = 0 at the start of each track or segment set",
        observation_level_m=obs_m,
    )


YIELD_FACTORS = (0.9, 0.99, 1.01, 1.1, 2.0, 10.0)
YIELD_PARTICLES = ("e+", "e-", "mu+", "mu-", "p")
YIELD_HEIGHTS_M = (2000.0, 10000.0, 20000.0)


def make_yield_tracks(
    profile: ft.IndexProfile, path_m: float = PATH_DEFAULT_M
) -> tuple[list[Segment], list[dict[str, Any]]]:
    """Single-segment vertical tracks at fixed heights and energies across threshold."""
    segments: list[Segment] = []
    index: list[dict[str, Any]] = []
    event = 0
    for particle in YIELD_PARTICLES:
        mass = _mass_charge(particle)[2]
        for h in YIELD_HEIGHTS_M:
            n_h = profile.n(h)
            e_th = ft.threshold_energy_gev(mass, n_h)
            for factor in YIELD_FACTORS:
                event += 1
                energy = e_th * factor
                start = (0.0, 0.0, h + 0.5 * path_m)
                segs = straight_segments(
                    event,
                    1,
                    particle,
                    energy,
                    start,
                    (0.0, 0.0, -1.0),
                    path_m,
                    1,
                    profile,
                )
                segments += segs
                index.append(
                    {
                        "event_id": event,
                        "particle": particle,
                        "height_m": h,
                        "energy_gev": energy,
                        "factor_threshold": factor,
                        "E_threshold_gev": e_th,
                    }
                )
    return segments, index


def make_split_track(
    profile: ft.IndexProfile,
    particle: str = "mu+",
    energy_gev: float = 20.0,
    height_m: float = 10000.0,
    zenith_deg: float = 20.0,
    total_m: float = 0.5,
    n_split: int = 1,
) -> list[Segment]:
    """One physical straight track centred at height_m, cut into n_split segments."""
    th = math.radians(zenith_deg)
    d = (math.sin(th), 0.0, -math.cos(th))
    centre = (0.0, 0.0, height_m)
    half = 0.5 * total_m
    start = (centre[0] - half * d[0], centre[1] - half * d[1], centre[2] - half * d[2])
    return straight_segments(
        1, 1, particle, energy_gev, start, d, total_m, n_split, profile
    )


def cmd_synth(args: argparse.Namespace) -> int:
    _require([args.atmprof])
    profile = ft.read_index_profile(args.atmprof)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    segs, index = make_yield_tracks(profile, args.path_m)
    meta = _synth_meta(
        args.atmprof,
        "synthetic yield/threshold tracks (c8val tracks synth)",
        OBS_LEVEL_SYNTH_M,
    )
    write_segment_table(out / "yield-threshold.csv", segs, meta)
    # threshold-energy table (Fig. 2.7 analogue)
    thr = ft.threshold_table(
        profile, [2000.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0], ft.MASS_GEV
    )
    _write_threshold_outputs(out, thr, args.plot)
    with (out / "yield-tracks.json").open("w") as fh:
        json.dump(index, fh, indent=1)
    print(f"{len(segs)} segments written to {out / 'yield-threshold.csv'}")
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    from .cerenk_ref import write_reference

    _require([args.segments])
    info = write_reference(args.segments, args.out)
    print(json.dumps(info))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    _require([args.atmprof])
    profile = ft.read_index_profile(args.atmprof)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = _synth_meta(
        args.atmprof,
        "synthetic step-split track (c8val tracks split)",
        OBS_LEVEL_SYNTH_M,
    )
    for n in args.splits:
        segs = make_split_track(
            profile,
            args.particle,
            args.energy_gev,
            args.height_m,
            args.zenith_deg,
            args.total_m,
            n,
        )
        write_segment_table(out / f"split-{n}.csv", segs, meta)
        print(f"split-{n}: {len(segs)} segments")
    return 0


# ----------------------------------------------------------------- comparisons


def _group_bunches(bunches: Sequence[Any]) -> dict[tuple[int, int, int], list[Any]]:
    groups: dict[tuple[int, int, int], list[Any]] = {}
    for b in bunches:
        groups.setdefault(b.key, []).append(b)
    return groups


def compare_yield(
    segments: Sequence[Segment],
    bunches: Sequence[Any],
    obs_level_m: float = OBS_LEVEL_SYNTH_M,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-segment comparison with Frank-Tamm. Returns (summary rows, per-segment rows)."""
    groups = _group_bunches(bunches)
    details: list[dict[str, Any]] = []
    for s in segments:
        mass = s.mass_gev
        index = ft.loglinear_index(s.z0, s.n0, s.z1, s.n1)
        yield_ft = ft.yield_per_segment(
            s.e0,
            s.e1,
            mass,
            s.z0,
            s.z1,
            s.path_length,
            s.n0,
            s.n1,
            charge=abs(s.charge),
        )
        emitted = float(sum(b.photons for b in groups.get(s.key, [])))
        e_mid = 0.5 * (s.e0 + s.e1)
        beta_mid = ft.beta_from_energy(e_mid, mass)
        n_mid = index(0.5 * (s.z0 + s.z1))
        sin2_mid = ft.sin2_theta_c(beta_mid, n_mid)
        if yield_ft <= 0.0:
            klass = "below_threshold"
        elif sin2_mid > AWAY_FACTOR * ft.threshold_scale(e_mid, mass):
            klass = "away"
        else:
            klass = "near_threshold"
        rel = (emitted - yield_ft) / yield_ft if yield_ft > 0 else float("nan")
        cos_absdiff = 0.0
        for b in groups.get(s.key, []):
            frac = (
                ((b.x - s.x0) * s.ux + (b.y - s.y0) * s.uy + (b.z - s.z0) * s.uz)
                / s.path_length
                if s.path_length > 0
                else 0.0
            )
            energy = s.e0 + (s.e1 - s.e0) * min(max(frac, 0.0), 1.0)
            beta_b = ft.beta_from_energy(energy, mass)
            expected = ft.cos_theta_c(beta_b, index(b.z))
            cos_absdiff = max(cos_absdiff, abs(b.cos_cone - expected))
        details.append(
            {
                "event_id": s.event_id,
                "track_id": s.track_id,
                "segment": s.segment,
                "pdg": s.pdg,
                "e_mid_gev": e_mid,
                "path_m": s.path_length,
                "yield_ft": yield_ft,
                "yield_emitted": emitted,
                "yield_rel_diff": rel,
                "cos_absdiff": cos_absdiff,
                "class": klass,
            }
        )
    summary: list[dict[str, Any]] = []
    for klass in ("away", "near_threshold", "below_threshold"):
        rows = [d for d in details if d["class"] == klass]
        summary.append(_row("segments", len(rows), {"class": klass}))
    away = [d for d in details if d["class"] == "away"]
    if away:
        summary.append(
            _row(
                "yield_rel_diff_max",
                max(abs(d["yield_rel_diff"]) for d in away),
                {"class": "away"},
            )
        )
        summary.append(
            _row(
                "cos_theta_absdiff_max",
                max(d["cos_absdiff"] for d in away),
                {"class": "away"},
            )
        )
    near = [d for d in details if d["class"] == "near_threshold"]
    if near:
        summary.append(
            _row(
                "yield_rel_diff_max",
                max(abs(d["yield_rel_diff"]) for d in near),
                {"class": "near_threshold"},
            )
        )
    summary.append(
        _row(
            "yield_emitted_total",
            sum(d["yield_emitted"] for d in details),
            {"class": "all"},
        )
    )
    summary.append(
        _row("yield_ft_total", sum(d["yield_ft"] for d in details), {"class": "all"})
    )
    return summary, details


def _write_parquet(path: str | Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pq.write_table(pa.table({"empty": pa.array([], type=pa.int64())}), str(path))
        return
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    pq.write_table(pa.table(cols), str(path))


def cmd_compare_yield(args: argparse.Namespace) -> int:
    _require([args.segments, args.emission])
    segments, _ = read_segment_table(args.segments)
    table = read_emission_table(args.emission)
    obs = _obs_level(args.segments)
    summary, details = compare_yield(segments, table.bunches, obs)
    _write_metrics(args.out, summary)
    if args.details:
        _write_parquet(args.details, details)
    away = [
        r
        for r in summary
        if r["metric"] == "yield_rel_diff_max" and r["bin"].get("class") == "away"
    ]
    print(
        f"away-of-threshold max |yield rel diff|: {away[0]['value'] if away else 'n/a'}"
    )
    return 0


def ring_radius_m(
    segments: Sequence[Segment], bunches: Sequence[Any], obs_m: float
) -> float:
    """Photon-weighted mean distance of the bunches' ground hits from the track's own impact."""
    first = min(segments, key=lambda s: s.segment)
    s_imp = (obs_m - first.z0) / first.uz
    imp = (first.x0 + s_imp * first.ux, first.y0 + s_imp * first.uy)
    num = 0.0
    den = 0.0
    for b in bunches:
        sb = (obs_m - b.z) / b.cz
        px = b.x + sb * b.cx
        py = b.y + sb * b.cy
        d = math.hypot(px - imp[0], py - imp[1])
        num += b.photons * d
        den += b.photons
    return num / den if den > 0 else float("nan")


def _obs_level(path: str | Path) -> float:
    _, meta = read_segment_table(path, validate=False)
    return float(meta.get("observation_level_m", OBS_LEVEL_SYNTH_M))


def compare_split_values(
    splits: dict[int, tuple[list[Segment], Sequence[Any], float]],
) -> list[dict[str, Any]]:
    """Total yield and ring radius per split count, relative to the smallest split count."""
    ns = sorted(splits)
    base_n = ns[0]
    y1 = sum(b.photons for b in splits[base_n][1])
    r1 = ring_radius_m(splits[base_n][0], splits[base_n][1], splits[base_n][2])
    rows: list[dict[str, Any]] = []
    for n in ns:
        segs, bunches, obs = splits[n]
        y = float(sum(b.photons for b in bunches))
        r = ring_radius_m(segs, bunches, obs)
        b = {"splits": n}
        rows.append(_row("yield_total", y, b))
        rows.append(_row("yield_rel_change", y / y1 - 1.0 if y1 else float("nan"), b))
        rows.append(_row("ring_radius_m", r, b))
        rows.append(_row("ring_radius_rel_change", r / r1 - 1.0, b))
    return rows


def cmd_compare_split(args: argparse.Namespace) -> int:
    splits: dict[int, tuple[list[Segment], Sequence[Any], float]] = {}
    files = []
    for n_text, seg_path, emi_path in args.split:
        n = int(n_text)
        files += [seg_path, emi_path]
    _require(files)
    for n_text, seg_path, emi_path in args.split:
        n = int(n_text)
        segs, _ = read_segment_table(seg_path)
        table = read_emission_table(emi_path)
        splits[n] = (segs, table.bunches, _obs_level(seg_path))
    rows = compare_split_values(splits)
    _write_metrics(args.out, rows)
    if args.plot or args.parquet:
        series = [
            {
                "splits": n,
                "yield_total": next(
                    r["value"]
                    for r in rows
                    if r["metric"] == "yield_total" and r["bin"]["splits"] == n
                ),
                "yield_rel_change": next(
                    r["value"]
                    for r in rows
                    if r["metric"] == "yield_rel_change" and r["bin"]["splits"] == n
                ),
                "ring_radius_m": next(
                    r["value"]
                    for r in rows
                    if r["metric"] == "ring_radius_m" and r["bin"]["splits"] == n
                ),
                "ring_radius_rel_change": next(
                    r["value"]
                    for r in rows
                    if r["metric"] == "ring_radius_rel_change"
                    and r["bin"]["splits"] == n
                ),
            }
            for n in sorted(splits)
        ]
        if args.parquet:
            _write_parquet(args.parquet, series)
        if args.plot:
            _plot_split(series, args.plot, args.label)
    return 0


# ----------------------------------------------------------------- plotting


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


C7_COLOUR = "#0072B2"
C8_COLOUR = "#E69F00"


def _plot_split(series: list[dict[str, Any]], path: str | Path, label: str) -> None:
    plt = _plt()
    n = [s["splits"] for s in series]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    axes[0].plot(
        n, [s["yield_rel_change"] for s in series], "o-", color=C7_COLOUR, label=label
    )
    axes[1].plot(
        n,
        [s["ring_radius_rel_change"] for s in series],
        "o-",
        color=C7_COLOUR,
        label=label,
    )
    for ax, title, ylab in (
        (axes[0], "total yield", "change relative to 1 segment"),
        (axes[1], "ground ring radius", "change relative to 1 segment"),
    ):
        ax.axhspan(-1e-3, 1e-3, color="0.85", zorder=0, label="gate ±1e-3")
        ax.set_xscale("log")
        ax.set_xlabel("number of segments")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_threshold_outputs(out: Path, rows: list[dict[str, Any]], plot: bool) -> None:
    _write_parquet(out / "threshold-vs-height.parquet", rows)
    if plot:
        plt = _plt()
        h = [r["height_m"] / 1000 for r in rows]
        fig, ax = plt.subplots(figsize=(5, 3.6), constrained_layout=True)
        for name, colour in (("e", C7_COLOUR), ("mu", C8_COLOUR), ("p", "0.3")):
            ax.plot(
                h,
                [r[f"E_threshold_{name}_gev"] for r in rows],
                "o-",
                color=colour,
                label=name,
            )
        ax.set_yscale("log")
        ax.set_xlabel("height a.s.l. [km]")
        ax.set_ylabel("threshold energy [GeV]")
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.legend(frameon=False)
        fig.savefig(out / "threshold-vs-height.png", dpi=150)
        plt.close(fig)


def _path_bins() -> np.ndarray:
    return np.logspace(-3, 4, 29)


def _energy_group(e: float) -> str:
    edges = [
        (0.0, 1.0, "E<1 GeV"),
        (1.0, 10.0, "1-10 GeV"),
        (10.0, 100.0, "10-100 GeV"),
        (100.0, math.inf, "E>=100 GeV"),
    ]
    for lo, hi, name in edges:
        if lo <= e < hi:
            return name
    return "E>=100 GeV"


def _particle_group(pdg: int) -> str:
    a = abs(pdg)
    if a == 11:
        return "e+-"
    if a == 13:
        return "mu+-"
    if a == 2212:
        return "p"
    return "other"


DEPTH_BANDS = [
    (0.0, 300.0, "X<300"),
    (300.0, 600.0, "300<X<600"),
    (600.0, 900.0, "600<X<900"),
    (900.0, 1200.0, "X>900"),
]


def _depth_group(x: float) -> str:
    for lo, hi, name in DEPTH_BANDS:
        if lo <= x < hi:
            return name
    return DEPTH_BANDS[-1][2]


def _thickness_function(atmprof: str | Path):
    """Vertical thickness X(h) [g/cm2] from the atmprof table, cached, log-linear in height.

    Rows with zero thickness (top of the table) are excluded from the interpolation.
    """
    alt, thick = [], []
    for line in Path(atmprof).read_text().splitlines():
        p = line.split()
        if len(p) < 3 or line.lstrip().startswith("#"):
            continue
        try:
            a, x = float(p[0]), float(p[2])
        except ValueError:
            continue
        if x > 0:
            alt.append(1000.0 * a)
            thick.append(x)
    h = np.asarray(alt)
    lx = np.log(np.asarray(thick))

    def x_of(z_m: float) -> float:
        if z_m < h[0] or z_m > h[-1]:
            raise ValueError(f"height {z_m} m outside the atmosphere table")
        return float(math.exp(np.interp(z_m, h, lx)))

    return x_of


def track_length_hists(
    code: str,
    segments: Sequence[Segment],
    weights: dict[tuple[int, int, int], float],
    atmprof: str | Path,
) -> list[dict[str, Any]]:
    """Photon-weighted path-length histograms of one code, per particle, depth and energy."""
    thickness = _thickness_function(atmprof)
    edges = _path_bins()
    rows: list[dict[str, Any]] = []
    cache: dict[float, float] = {}
    total = sum(weights.get(s.key, 0.0) for s in segments)
    acc: dict[tuple[str, str], np.ndarray] = {}
    for s in segments:
        w = weights.get(s.key, 0.0)
        if w <= 0:
            continue
        z_mid = 0.5 * (s.z0 + s.z1)
        key_z = round(z_mid, 3)
        if key_z not in cache:
            cache[key_z] = thickness(z_mid)
        dims = {
            "particle": _particle_group(s.pdg),
            "depth": _depth_group(cache[key_z]),
            "energy": _energy_group(0.5 * (s.e0 + s.e1)),
        }
        idx = int(
            np.clip(
                np.searchsorted(edges, s.path_length, side="right") - 1,
                0,
                len(edges) - 2,
            )
        )
        for dim, grp in dims.items():
            h = acc.setdefault((dim, grp), np.zeros(len(edges) - 1))
            h[idx] += w
    for (dim, grp), h in sorted(acc.items()):
        for i in range(len(h)):
            rows.append(
                {
                    "code": code,
                    "dimension": dim,
                    "group": grp,
                    "path_lo_m": float(edges[i]),
                    "path_hi_m": float(edges[i + 1]),
                    "weight": float(h[i]),
                    "fraction": float(h[i] / total) if total > 0 else float("nan"),
                }
            )
    return rows


def cmd_track_lengths(args: argparse.Namespace) -> int:
    _require([args.c7_segments, args.c8_segments, args.atmprof])
    rows: list[dict[str, Any]] = []
    all_hists: list[dict[str, Any]] = []
    shower_counts = {"c7": args.c7_showers, "c8": args.c8_showers}
    for code, seg_path, emi_path in (
        ("c7", args.c7_segments, args.c7_emission),
        ("c8", args.c8_segments, None),
    ):
        nsh = float(shower_counts[code])
        if nsh <= 0:
            raise ValueError("shower counts must be positive")
        segs, _ = read_segment_table(seg_path)
        rows.append(_row("segments_per_shower", len(segs) / nsh, {"code": code}))
        if emi_path:
            _require([emi_path])
            table = read_emission_table(emi_path)
            weights = {}
            for b in table.bunches:
                weights[b.key] = weights.get(b.key, 0.0) + b.photons
        else:
            weights = {
                s.key: ft.yield_per_segment(
                    s.e0,
                    s.e1,
                    s.mass_gev,
                    s.z0,
                    s.z1,
                    s.path_length,
                    s.n0,
                    s.n1,
                    charge=abs(s.charge),
                )
                for s in segs
            }
        weights = {k: v / nsh for k, v in weights.items()}
        rows.append(_row("photons_per_shower", sum(weights.values()), {"code": code}))
        hist = track_length_hists(code, segs, weights, args.atmprof)
        all_hists += hist
        for dim in ("particle", "depth", "energy"):
            groups = sorted({h["group"] for h in hist if h["dimension"] == dim})
            for g in groups:
                sel = [h for h in hist if h["dimension"] == dim and h["group"] == g]
                mids = np.array(
                    [math.sqrt(h["path_lo_m"] * h["path_hi_m"]) for h in sel]
                )
                w = np.array([h["weight"] for h in sel])
                mean = (
                    float((mids * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
                )
                rows.append(
                    _row(
                        "track_length_mean_m",
                        mean,
                        {"code": code, "dimension": dim, "group": g},
                    )
                )
    metrics = list(rows)
    for h in all_hists:
        metrics.append(
            _row(
                "track_length_fraction",
                h["fraction"],
                {
                    "code": h["code"],
                    "dimension": h["dimension"],
                    "group": h["group"],
                    "path_lo_m": h["path_lo_m"],
                    "path_hi_m": h["path_hi_m"],
                },
            )
        )
    _write_metrics(args.out, metrics)
    if args.parquet:
        _write_parquet(args.parquet, all_hists)
    if args.plot:
        _plot_track_lengths(all_hists, args.plot)
    return 0


def _plot_track_lengths(hists: list[dict[str, Any]], path: str | Path) -> None:
    plt = _plt()
    dims = [
        ("particle", ["e+-", "mu+-", "p", "other"]),
        ("depth", [b[2] for b in DEPTH_BANDS]),
        ("energy", ["E<1 GeV", "1-10 GeV", "10-100 GeV", "E>=100 GeV"]),
    ]
    fig, axes = plt.subplots(
        3, 4, figsize=(11, 7.5), sharex=True, constrained_layout=True
    )
    for r, (dim, groups) in enumerate(dims):
        for c, grp in enumerate(groups):
            ax = axes[r][c]
            for code, colour in (("c7", C7_COLOUR), ("c8", C8_COLOUR)):
                sel = sorted(
                    (
                        h
                        for h in hists
                        if h["code"] == code
                        and h["dimension"] == dim
                        and h["group"] == grp
                    ),
                    key=lambda h: h["path_lo_m"],
                )
                if sel:
                    edges_m = [h["path_lo_m"] for h in sel] + [sel[-1]["path_hi_m"]]
                    y = [h["fraction"] for h in sel]
                    ax.stairs(
                        y, edges_m, color=colour, linewidth=1.2, label=code.upper()
                    )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{dim}: {grp}", fontsize=8)
            ax.grid(True, color="0.9", linewidth=0.5)
            if r == 2:
                ax.set_xlabel("segment path length [m]")
            if c == 0:
                ax.set_ylabel("photon fraction per bin")
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------- filter identity


def _rows(path: Path) -> Counter:
    with path.open(newline="") as fh:
        return Counter(tuple(row) for row in csv.reader(fh) if row)


def cmd_filter_identity(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if not root.is_dir():
        raise Blocked(f"missing input directory: {root}")
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    pairs = [(d, d / "hits-filter-on.csv", d / "hits-filter-off.csv") for d in dirs]
    pairs = [p for p in pairs if p[1].exists() and p[2].exists()]
    if not pairs:
        raise Blocked(f"no hits-filter-{{on,off}}.csv pairs under {root}")
    rows: list[dict[str, Any]] = []
    for d, on_path, off_path in pairs:
        on, off = _rows(on_path), _rows(off_path)
        mismatch = sum((on - off).values()) + sum((off - on).values())
        b = {"case": d.name}
        rows.append(
            _row(
                "filter_identity_mismatch",
                float(mismatch),
                b,
                lo=float(mismatch),
                hi=float(mismatch),
            )
        )
        rows.append(_row("filter_identity_rows_on", float(sum(on.values())), b))
        rows.append(_row("filter_identity_rows_off", float(sum(off.values())), b))
    _write_metrics(args.out, rows)
    return 0


# ----------------------------------------------------------------- full replay


def read_light_csv(path: str | Path) -> dict[int, dict[str, np.ndarray]]:
    """Tolerant reader for light-replay CSV: telescope, photons (or weight) and time (ns).

    Accepted column names: telescope `tel`, `tel_id`, `telescope`, `tel_index`; photons
    `photons`, `weight`; time `time`, `t_ns`, `time_ns`. Shower/reuse columns are not used
    (the caller passes one shower).
    """
    alias = {
        "tel": ("tel", "tel_id", "telescope", "tel_index", "obsId"),
        "w": ("photons", "weight"),
        "t": ("time", "t_ns", "time_ns"),
    }
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        cols = {}
        for key, options in alias.items():
            found = [o for o in options if o in names]
            if not found:
                raise ValueError(f"{path}: none of {options} in columns {names}")
            cols[key] = found[0]
        has_xy = "hitX" in names and "hitY" in names
        data: dict[int, dict[str, list[float]]] = {}
        for row in reader:
            tel = int(float(row[cols["tel"]]))
            d = data.setdefault(tel, {"w": [], "t": [], "x": [], "y": []})
            d["w"].append(float(row[cols["w"]]))
            d["t"].append(float(row[cols["t"]]))
            if has_xy:
                d["x"].append(float(row["hitX"]))
                d["y"].append(float(row["hitY"]))
    return {k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in data.items()}


def replay_telescope_stats(
    c7: dict[int, dict[str, np.ndarray]],
    c8: dict[int, dict[str, np.ndarray]],
    radii: dict[int, float],
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Density ratio and photon-weighted mean time difference per telescope, bunch bootstrap."""

    def ratio_stat(a: np.ndarray, b: np.ndarray) -> float:
        return (
            float(b[:, 0].sum() / a[:, 0].sum()) if a[:, 0].sum() > 0 else float("nan")
        )

    def dt_stat(a: np.ndarray, b: np.ndarray) -> float:
        if a[:, 0].sum() <= 0 or b[:, 0].sum() <= 0:
            return float("nan")
        return float(b[:, 1].sum() / b[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum())

    rows: list[dict[str, Any]] = []
    for tel in sorted(set(c7) & set(c8)):
        r2 = math.pi * radii[tel] ** 2
        a = np.column_stack([c7[tel]["w"], c7[tel]["w"] * c7[tel]["t"]])
        b = np.column_stack([c8[tel]["w"], c8[tel]["w"] * c8[tel]["t"]])
        d7 = a[:, 0].sum() / r2
        d8 = b[:, 0].sum() / r2
        ratio = ratio_stat(a, b)
        dt = dt_stat(a, b)
        lo_r, hi_r = bootstrap_interval(ratio_stat, a, b, n_boot=n_boot, seed=seed)
        lo_t, hi_t = bootstrap_interval(dt_stat, a, b, n_boot=n_boot, seed=seed)
        bin_ = {"tel": tel}
        rows.append(_row("density_c7", d7, bin_))
        rows.append(_row("density_c8", d8, bin_))
        rows.append(_row("density_ratio", ratio, bin_, lo=lo_r, hi=hi_r))
        rows.append(_row("t_mean_diff_ns", dt, bin_, lo=lo_t, hi=hi_t))
    return rows


def cmd_full_replay(args: argparse.Namespace) -> int:
    from .readers import C7Run, shower_direction
    from .summary import bunch_times_rel_ns

    _require([args.light, args.iact])
    run = C7Run(args.iact)
    shower = next(iter(run.iter_showers()))
    direction = shower_direction(args.zenith_deg, args.azimuth_deg)
    c7: dict[int, dict[str, np.ndarray]] = {}
    radii: dict[int, float] = {}
    for reuse in shower.reuses[:1]:
        for tel_index, b in reuse.bunches.items():
            c7[tel_index] = {
                "w": np.asarray(b.photons, dtype=float),
                "t": bunch_times_rel_ns(b, direction, args.c7_shift_ns),
            }
    for tel in run.telescopes:
        radii[tel.index] = tel.r_m
    c8 = read_light_csv(args.light)
    # same time convention as the C7 side: subtract the arrival of the plane front through
    # the core at the photon position (hit offsets relative to the telescope centre)
    tels = {t.index: t for t in run.telescopes}
    c_m_per_ns = 0.299792458
    for tel_index, d in c8.items():
        tel = tels.get(tel_index)
        if tel is None or d["x"].size != d["t"].size:
            raise ValueError(
                f"C8 telescope {tel_index}: no matching C7 telescope or hit positions"
            )
        px, py = tel.x_m + d["x"], tel.y_m + d["y"]
        d["t"] = (
            d["t"]
            - (px * direction[0] + py * direction[1] + tel.z_m * direction[2])
            / c_m_per_ns
        )
    rows = replay_telescope_stats(c7, c8, radii, n_boot=args.bootstrap, seed=args.seed)
    if not rows:
        raise ValueError("no telescope with light on both sides")
    _write_metrics(args.out, rows)
    return 0


# --------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="c8val tracks", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser(
        "synth", help="synthetic yield/threshold table and threshold-vs-height"
    )
    s.add_argument("--atmprof", required=True)
    s.add_argument("--out", required=True, help="output directory (fixtures/tracks)")
    s.add_argument("--path-m", type=float, default=PATH_DEFAULT_M)
    s.add_argument("--plot", action="store_true")
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("split", help="one physical track cut into N segments")
    s.add_argument("--atmprof", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--splits", type=int, nargs="+", default=list(SPLITS_DEFAULT))
    s.add_argument("--particle", default="mu+", choices=sorted(PARTICLES))
    s.add_argument("--energy-gev", type=float, default=20.0)
    s.add_argument("--height-m", type=float, default=10000.0)
    s.add_argument("--zenith-deg", type=float, default=20.0)
    s.add_argument("--total-m", type=float, default=0.5)
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("reference", help="Python CERENK reference of a segment table")
    s.add_argument("--segments", required=True)
    s.add_argument(
        "--out", required=True, help="emission CSV (sidecar written next to it)"
    )
    s.set_defaults(func=cmd_reference)

    s = sub.add_parser("compare-yield", help="emission table against Frank-Tamm")
    s.add_argument("--segments", required=True)
    s.add_argument("--emission", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--details", help="optional per-segment Parquet")
    s.set_defaults(func=cmd_compare_yield)

    s = sub.add_parser(
        "compare-split", help="yield and ring radius against the split count"
    )
    s.add_argument(
        "--split",
        nargs=3,
        action="append",
        metavar=("N", "SEGMENTS", "EMISSION"),
        required=True,
    )
    s.add_argument("--out", required=True)
    s.add_argument("--label", default="reference")
    s.add_argument("--plot")
    s.add_argument("--parquet")
    s.set_defaults(func=cmd_compare_split)

    s = sub.add_parser(
        "track-lengths", help="photon-weighted track-length histograms C7 against C8"
    )
    s.add_argument("--c7-segments", required=True)
    s.add_argument("--c7-emission", help="photon weights of C7 (emission table)")
    s.add_argument("--c8-segments", required=True)
    s.add_argument(
        "--c7-showers", type=int, default=1, help="showers in the C7 segment table"
    )
    s.add_argument(
        "--c8-showers", type=int, default=1, help="showers in the C8 segment table"
    )
    s.add_argument("--atmprof", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--parquet")
    s.add_argument("--plot")
    s.set_defaults(func=cmd_track_lengths)

    s = sub.add_parser(
        "filter-identity", help="hits with cone filter on and off must be identical"
    )
    s.add_argument("--root", required=True, help="results/filter-identity")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_filter_identity)

    s = sub.add_parser(
        "full-replay",
        help="C7 dump showers through the C8 emitter against the C7 IACT file",
    )
    s.add_argument("--light", required=True, help="light-replay.csv")
    s.add_argument(
        "--iact", required=True, help="C7 IACT eventio file of the same shower"
    )
    s.add_argument("--out", required=True)
    s.add_argument("--zenith-deg", type=float, default=20.0)
    s.add_argument("--azimuth-deg", type=float, default=0.0)
    s.add_argument(
        "--c7-shift-ns",
        type=float,
        default=0.0,
        help="C7 FIXCHI clock shift (0 for FIXHEI)",
    )
    s.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.set_defaults(func=cmd_full_replay)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        return int(args.func(args) or 0)
    except Blocked as exc:
        print(f"c8val tracks {args.cmd}: BLOCKED: {exc}", file=sys.stderr)
        return 3
    except (ValueError, OSError) as exc:
        print(f"c8val tracks {args.cmd}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
