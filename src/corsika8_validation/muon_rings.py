"""Muon impact-centred light analysis for shower cases (validation plan 3, muon rows).

Per shower, the impact is the ground point of the primary-type muon of maximum energy at the
observation level (the muon track end point, so bending is included):

* C7: particle file DAT000001 of the block (ID = particle_description // 1000, 5 mu+, 6 mu-;
  x, y in cm, t in ns on the particle clock that starts at the FIXCHI start; CORSIKA frame =
  validation frame, IACT impact correction off).
* C8: out/particles/particles.parquet of the block (pdg 13 mu-, -13 mu+; x, y in m; time in s,
  on the clock that starts at the injection point; ``time_offset`` of out/cherenkov/config.yaml
  is |core - injection|/c).

Light sampling. Each photon bunch is one hit at distance d from the impact. The light density is
estimated as photons per sampling area: for every telescope (all of them, with or without light)
and every use of the array, the sampling area is the overlap of the telescope disk (radius r, centre
= configured position + core offset of the use) with the annulus at the impact. Density in a bin is
sum(photons) / sum(sampling area), pooled over showers. Ring profile: light in each 2 m annulus is
density x full annulus area (assumes azimuthal symmetry about the impact).

Metrics (bootstrap over showers, each code resampled separately, see gates.bootstrap_interval):

* light_per_impact_bin_ratio: C8/C7 density in impact-distance bins (gate +-2 %).
* ring_radius_ratio: C8/C7 light-weighted mean distance R of the ring profile (gate +-1 %).
* ring_width_68_ratio: C8/C7 of the 68 % half width w = (r84 - r16)/2 of the light distance
  distribution (r16, r84 = 16 % and 84 % light quantiles; for a Gaussian ring w = sigma).
* anchor_c7_ns, anchor_c8_ns: mean muon arrival residual at the observation level with the
  harness time zero (primary at the core, straight line at c). C7: t_DAT - Toff + S - (p.a)/c
  with Toff = (120 km - h_obs)/cos(theta)/c (IACT toffset convention) and S the FIXCHI shift;
  C8: t_particle - time_offset - (p.a)/c. Expected 0 (reference tolerance +-0.1 ns, the plan's
  time gate; not a muon gate in the plan).
* ring_time_c8_minus_c7_ns: photon-weighted mean of the harness time (summary.bunch_times_rel_ns)
  for hits within TIME_RADIUS_M of the impact, C8 minus C7 (reference tolerance +-0.1 ns).

Shower ids: block * block_size + i with i the 0-based shower index (C7: event_number - 1).
Usage: ``c8val muon-rings --case CASE.json --revision REV --out metrics.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .gates import DEFAULT_BOOTSTRAP, DEFAULT_SEED, bootstrap_interval, decide
from .readers import (
    C_LIGHT_M_PER_NS,
    C8Run,
    Telescope,
    _c7_shower,
    c8_to_validation_xy,
    shower_direction,
)
from .summary import bunch_times_rel_ns, c7_time_shift_ns, plane_delay_ns

DEFAULT_RAW = "/lustre/fs24/group/cta/users/maierg/corsika8/raw"
DEFAULT_EDGES_M = (0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
FINE_WIDTH_M = 2.0  # ring profile bin width
TIME_RADIUS_M = 40.0  # hits closer than this to the impact enter the ring-centre timing
TOP_OF_ATMOSPHERE_M = 120_000.0  # IACT toffset reference altitude
DEFAULT_OBS_LEVEL_M = (
    2156.0  # --observation-level of the CORSIKA8 muon runs (provenance)
)
ANCHOR_TOL_NS = 0.1  # reference tolerance for anchor offsets and ring-centre timing
RING_RADIUS_TOL = 0.01  # plan gate, muon rows
LIGHT_BIN_TOL = 0.02  # plan gate, muon rows
WIDTH_TOL = 0.05  # reference tolerance for the ring width ratio (not a plan gate)
# impact particle per primary: mu-/mu+ (C7 IDs 6/5, C8 pdg 13/-13); electron primaries use e- (C7 3, pdg 11)
MUON_C7_ID = {"mu-": 6, "mu+": 5, "electron": 3}
MUON_C8_PDG = {"mu-": 13, "mu+": -13, "electron": 11}


class Blocked(Exception):
    """Required raw output missing (exit code 3)."""


# ----------------------------------------------------------------- impacts


def c7_impacts(
    dat_path: str | Path, primary: str
) -> dict[int, tuple[float, float, float, float] | None]:
    """{event_number: (x_m, y_m, energy_gev, t_ns) or None} from the C7 particle file."""
    import corsikaio

    muon_id = MUON_C7_ID[primary]
    out: dict[int, tuple[float, float, float, float] | None] = {}
    f = corsikaio.CorsikaParticleFile(str(dat_path))
    for ev in f:
        number = int(np.asarray(ev.header["event_number"]).ravel()[0])
        p = ev.particles
        ids = np.asarray(p["particle_description"]).astype(np.int64) // 1000
        sel = ids == muon_id
        if not np.any(sel):
            out[number] = None
            continue
        energy = np.sqrt(
            np.asarray(p["px"], dtype=float) ** 2
            + np.asarray(p["py"], dtype=float) ** 2
            + np.asarray(p["pz"], dtype=float) ** 2
        )
        i = int(np.argmax(np.where(sel, energy, -1.0)))
        out[number] = (
            float(p["x"][i]) / 100.0,
            float(p["y"][i]) / 100.0,
            float(energy[i]),
            float(p["t"][i]),
        )
    return out


def c8_impacts(
    parquet_path: str | Path, primary: str
) -> dict[int, tuple[float, float, float, float]]:
    """{shower: (x_m, y_m, kinetic energy GeV, t_ns)} of the most energetic primary-type muon."""
    import pyarrow.parquet as pq

    t = pq.read_table(
        str(parquet_path),
        columns=["shower", "pdg", "kinetic_energy", "x", "y", "time"],
    ).to_pydict()
    pdg = MUON_C8_PDG[primary]
    best: dict[int, tuple[float, float, float, float]] = {}
    for s, p, e, x, y, tt in zip(
        t["shower"], t["pdg"], t["kinetic_energy"], t["x"], t["y"], t["time"]
    ):
        if int(p) != pdg:
            continue
        s = int(s)
        if s not in best or e > best[s][2]:
            xv, yv = c8_to_validation_xy(float(x), float(y))
            best[s] = (xv, yv, float(e), float(tt) * 1.0e9)  # time column in s
    return best


def c8_time_offset_ns(block_dir: Path) -> float:
    """C8 ``time_offset`` [ns] (|core - injection| / c) from the block's cherenkov config."""
    text = (block_dir / "out" / "cherenkov" / "config.yaml").read_text()
    m = re.search(r"^time_offset:\s*([-+0-9.eE]+)\s*$", text, re.MULTILINE)
    if m is None:
        raise ValueError(f"{block_dir}: time_offset missing in cherenkov config.yaml")
    return float(m.group(1))


# ----------------------------------------------------------------- geometry


def _disk_overlap(d, r: float, big_r) -> np.ndarray:
    """Area of the overlap of disk(centre distance d, radius r) and disk(radius big_r) [m^2].

    ``d`` and ``big_r`` broadcast; standard lens-area formula.
    """
    d, big_r = np.broadcast_arrays(np.asarray(d, float), np.asarray(big_r, float))
    out = np.zeros(d.shape)
    small = np.minimum(r, big_r)
    inside = d <= np.abs(big_r - r)
    outside = d >= r + big_r
    part = ~(inside | outside)
    out[inside] = np.pi * small[inside] ** 2
    dd = d[part]
    rr = np.full(dd.shape, float(r))
    rb = big_r[part]
    with np.errstate(divide="ignore", invalid="ignore"):
        ca = np.clip((dd * dd + rr * rr - rb * rb) / (2.0 * dd * rr), -1.0, 1.0)
        cb = np.clip((dd * dd + rb * rb - rr * rr) / (2.0 * dd * rb), -1.0, 1.0)
    kite = 0.5 * np.sqrt(
        np.clip(
            (-dd + rr + rb) * (dd + rr - rb) * (dd - rr + rb) * (dd + rr + rb),
            0.0,
            None,
        )
    )
    out[part] = rr * rr * np.arccos(ca) + rb * rb * np.arccos(cb) - kite
    return out


def sampling_cumulative(
    centres_x: np.ndarray,
    centres_y: np.ndarray,
    radii: np.ndarray,
    px: float,
    py: float,
    edges: Sequence[float],
) -> np.ndarray:
    """Sum over telescopes of the area of (telescope disk  intersect  disk(impact, edge)) [m^2]."""
    d = np.hypot(centres_x - px, centres_y - py)
    total = np.zeros(len(edges))
    for dt, rt in zip(d, radii):
        total += _disk_overlap(dt, float(rt), np.asarray(edges, float))
    return total


def _c7_muon_anchor_ns(t_ns, ix, iy, zenith_deg, shift_ns, obs_m) -> float:
    """C7 residual [ns]: 0 when the muon arrives at the core-plane time zero (IACT convention)."""
    a = shower_direction(
        zenith_deg, 0.0
    )  # azimuth enters only through the plane delay below
    toff = (
        (TOP_OF_ATMOSPHERE_M - obs_m)
        / math.cos(math.radians(zenith_deg))
        / C_LIGHT_M_PER_NS
    )
    return (
        float(t_ns)
        - toff
        + shift_ns
        - float(plane_delay_ns(np.array(ix), np.array(iy), 0.0, a))
    )


# ----------------------------------------------------------------- per-shower records


def _shower_record(
    shower,
    impact: tuple[float, float] | None,
    telescopes: Sequence[Telescope],
    fine_edges: Sequence[float],
    shift_ns: float = 0.0,
    direction: np.ndarray | None = None,
    anchor_ns: float = float("nan"),
) -> dict[str, Any]:
    """Per-shower sums on the fine distance grid.

    ``W``: photons per fine bin; ``A``: sampling area per fine bin (all telescopes and uses);
    ``tc``: [photons, photons * t] for hits within TIME_RADIUS_M (harness time convention).
    """
    fe = np.asarray(fine_edges, float)
    nf = len(fe) - 1
    rec: dict[str, Any] = {
        "W": np.zeros(nf),
        "A": np.zeros(nf),
        "tc": np.zeros(2),
        "impact": impact,
        "photons": 0.0,
        "anchor": anchor_ns,
    }
    if impact is None:
        return rec
    ix, iy = impact
    tx = np.array([t.x_m for t in telescopes], dtype=float)
    ty = np.array([t.y_m for t in telescopes], dtype=float)
    tr = np.array([t.r_m for t in telescopes], dtype=float)
    for reuse in shower.reuses:
        # all telescopes sample the annuli, with or without light; centres include the use offset
        cum = sampling_cumulative(
            tx + reuse.offset_x_m, ty + reuse.offset_y_m, tr, ix, iy, fe
        )
        rec["A"] += np.diff(cum)
        for b in reuse.bunches.values():
            w = np.asarray(b.photons, dtype=float)
            rec["photons"] += float(w.sum())
            d = np.hypot(np.asarray(b.x_m) - ix, np.asarray(b.y_m) - iy)
            idx = np.searchsorted(fe, d, side="right") - 1
            ok = (idx >= 0) & (idx < nf)
            np.add.at(rec["W"], idx[ok], w[ok])
            near = d < TIME_RADIUS_M
            if np.any(near) and direction is not None:
                t = bunch_times_rel_ns(b, direction, shift_ns)
                rec["tc"] += (float(w[near].sum()), float((w[near] * t[near]).sum()))
    return rec


def _complete(block_dir: Path) -> bool:
    prov = block_dir / "provenance.json"
    if not prov.exists():
        return False
    try:
        return json.loads(prov.read_text()).get("status") == "done"
    except OSError, ValueError:
        return False


def _telescopes(case: dict[str, Any]) -> list[Telescope]:
    tel_cfg = case["telescopes"]
    return [
        Telescope(
            i, float(x), float(y), float(tel_cfg["z_m"]), float(tel_cfg["radius_m"])
        )
        for i, (x, y) in enumerate(zip(tel_cfg["x_m"], tel_cfg["y_m"]))
    ]


def c7_header_start_m(iact_path: str | Path) -> float:
    """C7 starting height [m] as C7 used it (IACT header starting_height, cm)."""
    from eventio.iact import IACTFile

    for ev in IACTFile(str(iact_path)):
        return float(ev.header["starting_height"]) / 100.0
    raise Blocked(f"{iact_path}: no events")


def _start_shift_ns(
    case: dict[str, Any], zenith: float, h_c7: float | None = None
) -> tuple[float, float]:
    """(C7 FIXCHI shift [ns], C7 start height [m]); the shift is 0 unless fixed_depth.

    ``h_c7``: the C7 start height the run used (IACT header); default: the case height.
    """
    start = case.get("start", {})
    if start.get("mode") != "fixed_depth":
        return 0.0, DEFAULT_OBS_LEVEL_M
    h = float(h_c7) if h_c7 is not None else float(start["height_m"])
    return c7_time_shift_ns(h, zenith), h


def c7_records(
    block_dir: Path,
    case: dict[str, Any],
    telescopes: Sequence[Telescope],
    fine_edges: Sequence[float],
    block_index: int,
    block_size: int,
) -> dict[int, dict[str, Any]]:
    from .readers import C7Run

    run = C7Run(block_dir / "telescope.iact")
    zen = float(case["zenith_deg"])
    direction = shower_direction(zen, float(case.get("azimuth_deg", 0.0)))
    shift, _ = _start_shift_ns(
        case, zen, c7_header_start_m(block_dir / "telescope.iact")
    )
    impacts = c7_impacts(block_dir / "DAT000001", case["primary"])
    out: dict[int, dict[str, Any]] = {}
    group: list[Any] = []
    current: Any = object()

    def anchor_of(number: int, imp) -> float:
        if imp is None:
            return float("nan")
        return _c7_muon_anchor_ns(
            imp[3], imp[0], imp[1], zen, shift, DEFAULT_OBS_LEVEL_M
        )

    def flush(events: list[Any]) -> None:
        number = int(events[0].event_number)
        shower = _c7_shower(events, run.telescopes, number - 1)
        imp = impacts.get(number)
        out[block_index * block_size + number - 1] = _shower_record(
            shower,
            None if imp is None else (imp[0], imp[1]),
            telescopes,
            fine_edges,
            shift,
            direction,
            anchor_of(number, imp),
        )

    for ev in run._file:
        if ev.event_number != current and group:
            flush(group)
            group = []
        current = ev.event_number
        group.append(ev)
    if group:
        flush(group)
    # showers without any light in the IACT file still count (no light, impact known)
    for number, imp in impacts.items():
        sid = block_index * block_size + number - 1
        if sid not in out:
            out[sid] = _shower_record(
                _empty_shower(number - 1),
                None if imp is None else (imp[0], imp[1]),
                telescopes,
                fine_edges,
                shift,
                direction,
                anchor_of(number, imp),
            )
    return out


def _empty_shower(index: int):
    from .readers import ShowerLight

    return ShowerLight(code="c7", shower_index=index, reuses=[])


def c8_records(
    block_dir: Path,
    case: dict[str, Any],
    telescopes: Sequence[Telescope],
    fine_edges: Sequence[float],
    block_index: int,
    block_size: int,
) -> dict[int, dict[str, Any]]:
    cdir = block_dir / "out" / "cherenkov"
    zen = float(case["zenith_deg"])
    direction = shower_direction(zen, float(case.get("azimuth_deg", 0.0)))
    run = C8Run(cdir, [t.z_m for t in telescopes])
    t_off = c8_time_offset_ns(block_dir)
    impacts = c8_impacts(
        block_dir / "out" / "particles" / "particles.parquet", case["primary"]
    )

    def anchor_of(imp) -> float:
        if imp is None:
            return float("nan")
        return (
            float(imp[3])
            - t_off
            - float(plane_delay_ns(np.array(imp[0]), np.array(imp[1]), 0.0, direction))
        )

    out: dict[int, dict[str, Any]] = {}
    for shower in run.iter_showers(n_showers=block_size):
        sid = block_index * block_size + shower.shower_index
        imp = impacts.get(shower.shower_index)
        out[sid] = _shower_record(
            shower,
            None if imp is None else (imp[0], imp[1]),
            telescopes,
            fine_edges,
            0.0,
            direction,
            anchor_of(imp),
        )
    for index, imp in impacts.items():
        sid = block_index * block_size + index
        if sid not in out:
            out[sid] = _shower_record(
                _empty_shower(index),
                (imp[0], imp[1]),
                telescopes,
                fine_edges,
                0.0,
                direction,
                anchor_of(imp),
            )
    return out


def collect(
    case: dict[str, Any],
    revision: str,
    raw: Path,
    fine_edges: Sequence[float],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Records per code for all complete blocks of the case."""
    case_id = case["id"]
    block_size = int(case["block_size"])
    telescopes = _telescopes(case)
    root = raw / revision / case_id
    records: dict[str, dict[int, dict[str, Any]]] = {"c7": {}, "c8": {}}
    for code in ("c7", "c8"):
        for bdir in sorted(root.glob(f"{code}/block-*")):
            if not _complete(bdir):
                continue
            block_index = int(bdir.name.split("-")[1])
            if code == "c7":
                if (
                    not (bdir / "DAT000001").exists()
                    or not (bdir / "telescope.iact").exists()
                ):
                    raise Blocked(f"{bdir}: DAT000001 or telescope.iact missing")
                records[code].update(
                    c7_records(
                        bdir, case, telescopes, fine_edges, block_index, block_size
                    )
                )
            else:
                if not (bdir / "out" / "particles" / "particles.parquet").exists():
                    raise Blocked(f"{bdir}: out/particles/particles.parquet missing")
                records[code].update(
                    c8_records(
                        bdir, case, telescopes, fine_edges, block_index, block_size
                    )
                )
    return records


# ----------------------------------------------------------------- metrics


def _interval(fn, a, b, n_boot, seed):
    """Bootstrap interval, or (None, None) when too few resamples are finite (bins with
    no light in many resamples): the row is then marked underpowered."""
    try:
        return bootstrap_interval(fn, a, b, n_boot=n_boot, seed=seed)
    except ValueError:
        return None, None


def ring_profile(W: np.ndarray, A: np.ndarray, fine_edges: Sequence[float]):
    """(R, w68) [m] from pooled fine-bin sums W (photons) and A (sampling area).

    Light in a fine annulus = density x full annulus area; R = light-weighted mean radius;
    w68 = (r84 - r16) / 2 from the light distance quantiles.
    """
    fe = np.asarray(fine_edges, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.where(A > 0, W / np.where(A > 0, A, 1.0), 0.0)
    light = dens * np.pi * (fe[1:] ** 2 - fe[:-1] ** 2)
    total = light.sum()
    if not total > 0:
        return float("nan"), float("nan")
    mid = 0.5 * (fe[1:] + fe[:-1])
    radius = float((light * mid).sum() / total)
    cum = np.concatenate([[0.0], np.cumsum(light)]) / total
    r16 = float(np.interp(0.16, cum, fe))
    r84 = float(np.interp(0.84, cum, fe))
    return radius, 0.5 * (r84 - r16)


def compute_metrics(
    records: dict[str, dict[int, dict[str, Any]]],
    edges: Sequence[float],
    fine_edges: Sequence[float] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    edges = [float(e) for e in edges]
    if fine_edges is None:
        fine_edges = np.arange(
            0.0, max(edges[-1], 300.0) + FINE_WIDTH_M / 2, FINE_WIDTH_M
        )
    fe = np.asarray(
        fine_edges, float
    )  # grid of the records; must contain the coarse edges
    coarse_idx = []
    for e in edges:
        hit = np.flatnonzero(np.isclose(fe, e))
        if hit.size == 0:
            raise ValueError(f"coarse edge {e} m is not on the fine grid")
        coarse_idx.append(int(hit[0]))

    rows: list[dict[str, Any]] = []
    usable: dict[str, list[dict[str, Any]]] = {}
    for code in ("c7", "c8"):
        recs = [r for r in records[code].values() if r["impact"] is not None]
        usable[code] = recs
        rows.append(
            {
                "metric": "showers_with_impact",
                "bin": {"code": code},
                "value": float(len(recs)),
            }
        )
        if recs:
            ix = np.array([r["impact"][0] for r in recs])
            iy = np.array([r["impact"][1] for r in recs])
            rows.append(
                {
                    "metric": "impact_x_mean_m",
                    "bin": {"code": code},
                    "value": float(ix.mean()),
                }
            )
            rows.append(
                {
                    "metric": "impact_y_mean_m",
                    "bin": {"code": code},
                    "value": float(iy.mean()),
                }
            )
    if not usable["c7"] or not usable["c8"]:
        raise Blocked("both codes need showers with a muon impact")

    a7, a8 = usable["c7"], usable["c8"]
    # samples: (n, 2, nf) with [photons, sampling area] per fine bin
    s7 = np.array([np.stack([r["W"], r["A"]]) for r in a7])
    s8 = np.array([np.stack([r["W"], r["A"]]) for r in a8])
    if s7[:, 0].sum() <= 0 or s8[:, 0].sum() <= 0:
        raise Blocked("no light on one side")

    def coarse(s, k):
        i0, i1 = coarse_idx[k], coarse_idx[k + 1]
        return s[:, :, i0:i1].sum(axis=2)  # (n, 2)

    for k in range(len(edges) - 1):
        c7, c8 = coarse(s7, k), coarse(s8, k)
        bin_ = {"d_lo_m": edges[k], "d_hi_m": edges[k + 1]}
        if c7[:, 0].sum() <= 0 or c8[:, 0].sum() <= 0 or c7[:, 1].sum() <= 0:
            rows.append(
                {"metric": "light_per_impact_bin_ratio", "bin": bin_, "value": None}
            )
            continue

        def ratio(a, b):
            return (b[:, 0].sum() / b[:, 1].sum()) / (a[:, 0].sum() / a[:, 1].sum())

        value = ratio(c7, c8)
        lo, hi = _interval(ratio, c7, c8, n_boot, seed)
        row = {
            "metric": "light_per_impact_bin_ratio",
            "bin": {
                **bin_,
                "photons_c7": float(c7[:, 0].sum()),
                "photons_c8": float(c8[:, 0].sum()),
            },
            "value": float(value),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "gate": [1 - LIGHT_BIN_TOL, 1 + LIGHT_BIN_TOL],
        }
        if lo is None:
            row["underpowered"] = True
        else:
            row["verdict"] = decide(lo, hi, 1 - LIGHT_BIN_TOL, 1 + LIGHT_BIN_TOL)
        rows.append(row)

    def ring_radius(a, b):  # C8 / C7, same orientation as the point estimate
        return ring_profile(*b.sum(axis=0), fe)[0] / ring_profile(*a.sum(axis=0), fe)[0]

    def ring_width(a, b):
        return ring_profile(*b.sum(axis=0), fe)[1] / ring_profile(*a.sum(axis=0), fe)[1]

    R7, w7 = ring_profile(*s7.sum(axis=0), fe)
    R8, w8 = ring_profile(*s8.sum(axis=0), fe)
    for name, fn, value, tol in (
        ("ring_radius_ratio", ring_radius, R8 / R7, RING_RADIUS_TOL),
        ("ring_width_68_ratio", ring_width, w8 / w7, WIDTH_TOL),
    ):
        lo, hi = _interval(fn, s7, s8, n_boot, seed)
        row = {
            "metric": name,
            "bin": {
                "radius_c7_m": R7,
                "radius_c8_m": R8,
                "w68_c7_m": w7,
                "w68_c8_m": w8,
            },
            "value": float(value),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "gate": [1 - tol, 1 + tol],
        }
        if lo is None:
            row["underpowered"] = True
        else:
            row["verdict"] = decide(lo, hi, 1 - tol, 1 + tol)
        rows.append(row)

    # anchor residuals (muon, per code) and ring-centre timing difference
    for code, recs, name in (("c7", a7, "anchor_c7_ns"), ("c8", a8, "anchor_c8_ns")):
        vals = np.array([r["anchor"] for r in recs], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        lo, hi = _anchor_interval(vals, n_boot, seed)
        row = {
            "metric": name,
            "bin": {"code": code, "n_muons": int(vals.size)},
            "value": float(vals.mean()),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "gate": [-ANCHOR_TOL_NS, ANCHOR_TOL_NS],
        }
        if lo is None:
            row["underpowered"] = True
        else:
            row["verdict"] = decide(lo, hi, -ANCHOR_TOL_NS, ANCHOR_TOL_NS)
        rows.append(row)

    t7 = np.array([r["tc"] for r in a7])
    t8 = np.array([r["tc"] for r in a8])
    if t7[:, 0].sum() > 0 and t8[:, 0].sum() > 0:

        def dt(a, b):
            return b[:, 1].sum() / b[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum()

        value = dt(t7, t8)
        lo, hi = _interval(dt, t7, t8, n_boot, seed)
        row = {
            "metric": "ring_time_c8_minus_c7_ns",
            "bin": {"d_lo_m": 0.0, "d_hi_m": TIME_RADIUS_M},
            "value": float(value),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "gate": [-ANCHOR_TOL_NS, ANCHOR_TOL_NS],
        }
        if lo is None:
            row["underpowered"] = True
        else:
            row["verdict"] = decide(lo, hi, -ANCHOR_TOL_NS, ANCHOR_TOL_NS)
        rows.append(row)
    return rows


def _anchor_interval(vals: np.ndarray, n_boot: int, seed: int):
    """Percentile 95 % bootstrap of the mean of one code's per-muon residuals."""
    try:
        return bootstrap_interval(
            lambda a, _b: float(np.mean(a)), vals, vals, n_boot=n_boot, seed=seed
        )
    except ValueError:
        return None, None


# ----------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="c8val muon-rings", description=__doc__.split("\n")[0]
    )
    p.add_argument("--case", required=True, type=Path, help="case JSON file")
    p.add_argument(
        "--revision",
        default=None,
        help="raw-output revision (default: newest in containers/images.json, as merge)",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--raw", type=Path, default=Path(os.environ.get("C8VAL_RAW", DEFAULT_RAW))
    )
    p.add_argument("--edges", type=float, nargs="+", default=list(DEFAULT_EDGES_M))
    p.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--append",
        action="store_true",
        help="merge the rows into an existing metrics list in --out (replacing earlier muon-ring rows)",
    )
    args = p.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        case = json.loads(args.case.read_text())
        edges = [float(e) for e in args.edges]
        if any(b <= a for a, b in itertools.pairwise(edges)):
            raise ValueError("edges must increase")
        if args.revision is None:
            from .execute import Env, resolve_revision

            args.revision = resolve_revision(Env.from_environ(), None)
        top = max(edges[-1], 300.0)
        fine = np.arange(0.0, top + FINE_WIDTH_M / 2, FINE_WIDTH_M)
        records = collect(case, args.revision, args.raw, fine)
        rows = compute_metrics(records, edges, fine, args.bootstrap, args.seed)
    except Blocked as exc:
        print(f"c8val muon-rings: BLOCKED: {exc}", file=sys.stderr)
        return 3
    except (ValueError, OSError, KeyError) as exc:
        print(f"c8val muon-rings: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and args.out.exists():
        old = json.loads(args.out.read_text())
        old = old["metrics"] if isinstance(old, dict) else old
        names = {r["metric"] for r in rows}
        rows = [r for r in old if r["metric"] not in names] + rows
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
