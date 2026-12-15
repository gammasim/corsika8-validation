"""Light-pool observables per shower, reuse and telescope, and their C8 - C7 comparison.

CLI (arguments after the ``lightpool`` word):

* ``summarize --code c7|c8 --run-dir DIR --case CASE --block N --out DIR``: writes
  ``lightpool.parquet`` (one row per shower, reuse and telescope) and
  ``lightpool_hists.parquet`` (photon-weighted histograms per block, reuse and telescope).
* ``compare --case CASE --lightpool PATHS... --out metrics.json [--append]``: writes the
  ``lp_*`` metrics (see ``compare_lightpool``). ``--append`` merges them into an existing
  metrics.json (replacing earlier ``lp_*`` rows), so that the runner evaluates the gates.

Per photon bunch (photon-weighted, bunches with finite time and photons > 0):

* photon direction ``d = (cx, cy, -sqrt(1 - cx^2 - cy^2))`` (ground-bound photons travel
  downwards, cx, cy as written by the code, validation frame);
* ``angle_axis``: angle between d and the shower propagation axis ``a``;
* ``angle_pointing``: angle between d and the pointing direction (case key ``pointing``
  {"zenith_deg", "azimuth_deg"}, same convention as the shower; default = the shower
  direction, i.e. on-axis telescopes);
* time: relative to the plane front through the core, as in summary.py
  (``summary.bunch_times_rel_ns``);
* emission height: a.s.l. (``zem_m``).

Per row: ``angle_axis_mean_deg`` is photon-weighted; ``angle_axis_w68_deg`` is the central
68 % width q84 - q16 of the photon-weighted angle distribution; ``t_q10_ns``/``t_q90_ns`` are
photon-weighted quantiles (linear interpolation of the cumulative weight at (k - 0.5) / W
positions); ``t_rms_ns`` as in summary.py.

Geometry: ``gx_m, gy_m`` is the ground position of the telescope centre (configured position
plus reuse array offset, validation frame, core at the origin); ``r_plane_m`` the distance
from the core in the shower plane; ``r_ground_m`` = |(gx, gy)|; ``az_ground_deg`` the azimuth
of (gx, gy) from north (x), 0..360.

Comparison (``compare_lightpool``): all pooled statistics are photon-weighted sums over rows
in a bin (ratio of sums), bootstrapped over showers (B = 2000, fixed seed, C7 and C8 resampled
independently, reuses and telescopes of a shower kept together), as in compare.py.
Metrics (``lp_`` prefix so that they never clash with compare.py):

* plane radial bins (case ``analysis.lightpool.radial_edges_m``, default
  ``analysis.radial_edges_m``): ``lp_density_ratio``, ``lp_t_mean_diff_ns``, ``lp_t_rms_ratio``,
  ``lp_t_q10_diff_ns``, ``lp_t_q90_diff_ns``, ``lp_angle_mean_diff_deg``,
  ``lp_angle_width68_ratio``, ``lp_angle_point_mean_diff_deg``, ``lp_emission_height_diff_m``,
  and per code values ``lp_density_c7|c8`` (photons/m^2), ``lp_t_mean_c7|c8``,
  ``lp_t_rms_c7|c8``, ``lp_angle_mean_c7|c8``, ``lp_angle_width68_c7|c8``,
  ``lp_emission_height_c7|c8``;
* ground radial bins (``ground_edges_m``): ``lp_density_ratio_ground``, ``lp_density_ground_c7|c8``;
* azimuthal profiles at fixed ground r (``analysis.lightpool.az_r_ranges_m`` x ``az_bins``
  equal azimuth bins from north): ``lp_density_ratio_az``, ``lp_density_az_c7|c8``,
  ``lp_t_mean_diff_az_ns``;
* ellipticity of the ground density (rows with r_ground < ``ellipticity_r_max_m``, weights =
  density, second moments about the core): ``lp_ellipticity_c7|c8`` and ``lp_ellipticity_diff``
  (C8 - C7), with e = sqrt((Sxx - Syy)^2 + 4 Sxy^2) / (Sxx + Syy) (= (l1 - l2)/(l1 + l2)).
  A Gaussian with sigma_x / sigma_y = 2 gives e = 0.6. Moments about the core include any
  centroid shift, which is intended for the field comparison.

Metric bins use the compare.py layout ``{"r_lo_m", "r_hi_m", "az_lo_deg", "az_hi_deg"}``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import summary
from .compare import (
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    azimuth_bins,
    radial_bins,
)
from .readers import C7Run, C8Run, shower_direction

# ---- table schema -------------------------------------------------------------------
LP_COLUMNS = [
    "code",
    "case_id",
    "block",
    "shower_id",
    "reuse_id",
    "tel_id",
    "tel_x_m",
    "tel_y_m",
    "tel_z_m",
    "tel_r_m",
    "gx_m",
    "gy_m",
    "r_plane_m",
    "r_ground_m",
    "az_ground_deg",
    "photons",
    "density_m2",
    "n_bunches",
    "angle_axis_mean_deg",
    "angle_axis_w68_deg",
    "angle_pointing_mean_deg",
    "t_mean_ns",
    "t_rms_ns",
    "t_q10_ns",
    "t_q90_ns",
    "emission_alt_m",
]
LP_INT = {"block", "shower_id", "reuse_id", "tel_id", "n_bunches"}
LP_STR = {"code", "case_id"}
HIST_COLUMNS = [
    "code",
    "case_id",
    "block",
    "reuse_id",
    "tel_id",
    "gx_m",
    "gy_m",
    "quantity",
    "bin_lo",
    "bin_hi",
    "count",
]
HIST_QUANTITIES = ("angle_axis_deg", "angle_pointing_deg", "time_ns", "emission_alt_m")
# default histogram edges (overridden by analysis.lightpool.hist)
DEFAULT_HIST_EDGES = {
    "angle_axis_deg": np.arange(0.0, 2.5 + 1e-9, 0.025),
    "angle_pointing_deg": np.arange(0.0, 2.5 + 1e-9, 0.025),
    "time_ns": np.arange(-20.0, 120.0 + 1e-9, 0.5),
    "emission_alt_m": np.arange(0.0, 30000.0 + 1e-9, 250.0),
}
DEFAULT_HIST_R_RANGES = [[0.0, 100.0], [100.0, 300.0], [300.0, 600.0]]
QUANT_KEYS = ("t_mean", "t_rms", "t_q10", "t_q90", "ang_ax", "ang_w", "ang_pt", "zem")
_QUANT_SRC = {
    "t_mean": "t_mean_ns",
    "t_rms": "t_rms_ns",
    "t_q10": "t_q10_ns",
    "t_q90": "t_q90_ns",
    "ang_ax": "angle_axis_mean_deg",
    "ang_w": "angle_axis_w68_deg",
    "ang_pt": "angle_pointing_mean_deg",
    "zem": "emission_alt_m",
}


# ---- diagnostic layouts ---------------------------------------------------------------
GRID_HALF = 15  # 31 x 31 spheres
GRID_SPACING_M = 20.0
RING_RADII_M = (350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 700.0, 800.0, 900.0, 1000.0)
RING_AZIMUTHS = 8
SPHERE_RADIUS_M = 5.0
SPHERE_Z_M = 5.0


def grid_layout() -> dict[str, Any]:
    """31 x 31 Cartesian grid of 5 m spheres at 20 m spacing centred on the core (961)."""
    pts = [
        (GRID_SPACING_M * i, GRID_SPACING_M * j)
        for i in range(-GRID_HALF, GRID_HALF + 1)
        for j in range(-GRID_HALF, GRID_HALF + 1)
    ]
    return {
        "x_m": [x for x, _ in pts],
        "y_m": [y for _, y in pts],
        "z_m": SPHERE_Z_M,
        "radius_m": SPHERE_RADIUS_M,
    }


def ring_layout() -> dict[str, Any]:
    """Rings at RING_RADII_M with RING_AZIMUTHS equidistant azimuths from north (80 spheres)."""
    xs, ys = [], []
    for r in RING_RADII_M:
        for k in range(RING_AZIMUTHS):
            phi = math.radians(360.0 * k / RING_AZIMUTHS)
            xs.append(round(r * math.cos(phi), 3))
            ys.append(round(r * math.sin(phi), 3))
    return {"x_m": xs, "y_m": ys, "z_m": SPHERE_Z_M, "radius_m": SPHERE_RADIUS_M}


# ---- case configuration ---------------------------------------------------------------
def lp_config(case: dict[str, Any]) -> dict[str, Any]:
    """Light-pool analysis settings with defaults (see module docstring)."""
    analysis = case.get("analysis", {})
    lp = dict(analysis.get("lightpool", {}))
    plane = lp.get("radial_edges_m", analysis.get("radial_edges_m"))
    if plane is None:
        raise ValueError(
            "light-pool analysis needs radial_edges_m (plane distance bins)"
        )
    ground = lp.get("ground_edges_m", plane)
    return {
        "radial_edges_m": [float(v) for v in plane],
        "ground_edges_m": [float(v) for v in ground],
        "az_bins": int(lp.get("az_bins", 12)),
        "az_r_ranges_m": [[float(a), float(b)] for a, b in lp.get("az_r_ranges_m", [])],
        "ellipticity_r_max_m": float(lp.get("ellipticity_r_max_m", 300.0)),
        "hist_r_ranges_m": [
            [float(a), float(b)]
            for a, b in lp.get("hist_r_ranges_m", DEFAULT_HIST_R_RANGES)
        ],
        "hist": hist_edges(lp.get("hist", {})),
    }


def hist_edges(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    for q in HIST_QUANTITIES:
        e = np.asarray(cfg.get(q, DEFAULT_HIST_EDGES[q]), dtype=np.float64)
        if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0):
            raise ValueError(f"histogram edges of {q} must be increasing")
        out[q] = e
    return out


def pointing_direction(case: dict[str, Any]) -> np.ndarray:
    """Unit pointing direction from case ``pointing`` (default: the shower direction)."""
    p = case.get("pointing")
    if p is None:
        return shower_direction(float(case["zenith_deg"]), float(case["azimuth_deg"]))
    return shower_direction(float(p["zenith_deg"]), float(p["azimuth_deg"]))


# ---- photon-level helpers -----------------------------------------------------------
def photon_directions(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    """(N, 3) unit photon directions from the direction cosines (cz < 0: towards the ground)."""
    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    cz = -np.sqrt(np.clip(1.0 - cx * cx - cy * cy, 0.0, None))
    return np.stack([cx, cy, cz], axis=1)


def angle_deg(dirs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(dirs @ ref, -1.0, 1.0)))


def weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, qs: Sequence[float]
) -> np.ndarray:
    """Quantiles of a weighted sample (weights > 0), midpoint cumulative-weight interpolation."""
    qs = np.asarray(qs, dtype=np.float64)
    if values.size == 0:
        return np.full(qs.shape, np.nan)
    order = np.argsort(values, kind="stable")
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    c = (cw - 0.5 * w) / cw[-1]
    return np.interp(qs, c, v)


def _bunch_arrays(
    b: Any, axis: np.ndarray, pointing: np.ndarray, shift_ns: float
) -> dict[str, np.ndarray] | None:
    """Photon arrays of the usable bunches of one telescope (None when there are none)."""
    if b is None or len(b) == 0:
        return None
    w = np.asarray(b.photons, dtype=np.float64)
    ok = (w > 0) & np.isfinite(b.t_ns) & np.isfinite(b.cx) & np.isfinite(b.cy)
    if not np.any(ok):
        return None
    dirs = photon_directions(b.cx[ok], b.cy[ok])
    t = summary.bunch_times_rel_ns(b, axis, shift_ns)[ok]
    return {
        "w": w[ok],
        "angle_axis_deg": angle_deg(dirs, axis),
        "angle_pointing_deg": angle_deg(dirs, pointing),
        "time_ns": t,
        "emission_alt_m": np.asarray(b.zem_m, dtype=np.float64)[ok],
    }


def _nan_stats() -> dict[str, float]:
    nan = float("nan")
    return {
        "angle_axis_mean_deg": nan,
        "angle_axis_w68_deg": nan,
        "angle_pointing_mean_deg": nan,
        "t_mean_ns": nan,
        "t_rms_ns": nan,
        "t_q10_ns": nan,
        "t_q90_ns": nan,
        "emission_alt_m": nan,
        "n_bunches": 0,
    }


def _stats(arr: dict[str, np.ndarray] | None, n_bunches: int) -> dict[str, float]:
    if arr is None:
        return _nan_stats()
    w = arr["w"]
    tot = float(w.sum())
    t = arr["time_ns"]
    tm = float(np.sum(w * t) / tot)
    trms = math.sqrt(max(float(np.sum(w * (t - tm) ** 2) / tot), 0.0))
    q16, q84 = weighted_quantiles(arr["angle_axis_deg"], w, [0.16, 0.84])
    q10, q90 = weighted_quantiles(t, w, [0.10, 0.90])
    return {
        "angle_axis_mean_deg": float(np.sum(w * arr["angle_axis_deg"]) / tot),
        "angle_axis_w68_deg": float(q84 - q16),
        "angle_pointing_mean_deg": float(np.sum(w * arr["angle_pointing_deg"]) / tot),
        "t_mean_ns": tm,
        "t_rms_ns": trms,
        "t_q10_ns": float(q10),
        "t_q90_ns": float(q90),
        "emission_alt_m": float(np.sum(w * arr["emission_alt_m"]) / tot),
        "n_bunches": int(w.size),
    }


# ---- summarize ------------------------------------------------------------------------
def _accumulate(
    acc: dict[tuple, dict[str, np.ndarray]],
    key: tuple,
    arr: dict[str, np.ndarray] | None,
    edges: dict[str, np.ndarray],
) -> None:
    if arr is None:
        return
    slot = acc.setdefault(key, {})
    for q in HIST_QUANTITIES:
        counts, _ = np.histogram(arr[q], bins=edges[q], weights=arr["w"])
        slot[q] = slot.get(q, 0.0) + counts


def shower_rows(
    shower: Any,
    *,
    code: str,
    case_id: str,
    block: int,
    shower_id: int,
    telescopes: tuple,
    axis: np.ndarray,
    pointing: np.ndarray,
    shift_ns: float = 0.0,
    hist_edges_: dict[str, np.ndarray] | None = None,
    hist_acc: dict | None = None,
) -> list[dict[str, Any]]:
    """Rows of one shower (all reuses and telescopes); histograms go to ``hist_acc``."""
    rows: list[dict[str, Any]] = []
    for reuse in shower.reuses:
        for tel in telescopes:
            b = reuse.bunches.get(tel.index)
            arr = _bunch_arrays(b, axis, pointing, shift_ns)
            n_all = 0 if b is None else len(b)
            photons = 0.0 if b is None else float(np.sum(b.photons))
            gx = tel.x_m + reuse.offset_x_m
            gy = tel.y_m + reuse.offset_y_m
            v = np.array([gx, gy, tel.z_m], dtype=np.float64)
            perp = v - float(v @ axis) * axis
            stats = _stats(arr, n_all)
            area = math.pi * tel.r_m**2
            row: dict[str, Any] = {
                "code": code,
                "case_id": case_id,
                "block": int(block),
                "shower_id": int(shower_id),
                "reuse_id": int(reuse.reuse_id),
                "tel_id": int(tel.index),
                "tel_x_m": tel.x_m,
                "tel_y_m": tel.y_m,
                "tel_z_m": tel.z_m,
                "tel_r_m": tel.r_m,
                "gx_m": float(gx),
                "gy_m": float(gy),
                "r_plane_m": float(np.linalg.norm(perp)),
                "r_ground_m": float(math.hypot(gx, gy)),
                "az_ground_deg": float(math.degrees(math.atan2(gy, gx)) % 360.0),
                "photons": photons,
                "density_m2": photons / area,
                **stats,
            }
            rows.append(row)
            if hist_acc is not None and hist_edges_ is not None:
                key = (int(reuse.reuse_id), int(tel.index), round(gx, 3), round(gy, 3))
                _accumulate(hist_acc, key, arr, hist_edges_)
    return rows


def _hist_rows(
    acc: dict[tuple, dict[str, np.ndarray]],
    edges: dict[str, np.ndarray],
    *,
    code: str,
    case_id: str,
    block: int,
) -> list[dict[str, Any]]:
    out = []
    for (reuse_id, tel_id, gx, gy), per_q in sorted(acc.items()):
        for q, counts in per_q.items():
            e = edges[q]
            for i in np.flatnonzero(counts > 0):
                out.append(
                    {
                        "code": code,
                        "case_id": case_id,
                        "block": int(block),
                        "reuse_id": int(reuse_id),
                        "tel_id": int(tel_id),
                        "gx_m": float(gx),
                        "gy_m": float(gy),
                        "quantity": q,
                        "bin_lo": float(e[i]),
                        "bin_hi": float(e[i + 1]),
                        "count": float(counts[i]),
                    }
                )
    return out


def _table(rows: list[dict[str, Any]], columns: list[str], int_cols=(), str_cols=()):
    import pyarrow as pa

    data = {}
    for c in columns:
        vals = [r[c] for r in rows]
        if c in int_cols:
            data[c] = pa.array([int(v) for v in vals], type=pa.int64())
        elif c in str_cols or c == "quantity":
            data[c] = pa.array([str(v) for v in vals], type=pa.string())
        else:
            data[c] = pa.array([float(v) for v in vals], type=pa.float64())
    return pa.table(data)


def write_lightpool(
    out_dir: str | Path, rows: list[dict[str, Any]], hist_rows: list[dict[str, Any]]
) -> tuple[Path, Path]:
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lp = out / "lightpool.parquet"
    hp = out / "lightpool_hists.parquet"
    pq.write_table(_table(rows, LP_COLUMNS, LP_INT, LP_STR), lp)
    pq.write_table(
        _table(
            hist_rows,
            HIST_COLUMNS,
            {"block", "reuse_id", "tel_id"},
            {"code", "case_id"},
        ),
        hp,
    )
    return lp, hp


def summarize(
    code: str,
    run_dir: str | Path,
    case: dict[str, Any],
    block: int,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Light-pool table and histograms of one block (C7 eventio or C8 Parquet run dir)."""
    run_dir = Path(run_dir)
    family = code.split("-")[0]
    zenith = float(case["zenith_deg"])
    azimuth = float(case["azimuth_deg"])
    axis = shower_direction(zenith, azimuth)
    pointing = pointing_direction(case)
    cfg = lp_config(case)
    case_id = str(case["id"])
    block_size = summary._block_size(case)
    edges = cfg["hist"]

    if family == "c7":
        iacts = sorted(run_dir.glob("*.iact"))
        if len(iacts) != 1:
            raise FileNotFoundError(f"expected one *.iact file in {run_dir}")
        run = C7Run(iacts[0])
        telescopes = run.telescopes
        shift = 0.0
        start = dict(case.get("start", {}))
        if start.get("mode") == "fixed_depth":
            shift = summary.c7_time_shift_ns(float(start["height_m"]), zenith)
        shower_iter = run.iter_showers()
    elif family == "c8":
        cher = None
        for cand in (run_dir / "out" / "cherenkov", run_dir / "cherenkov"):
            if (cand / "light.parquet").exists():
                cher = cand
                break
        if cher is None:
            raise FileNotFoundError(f"no light.parquet under {run_dir}")
        _xs, _ys, zs, _r = summary._case_telescopes(case)
        run8 = C8Run(cher, zs)
        telescopes = run8.telescopes
        shift = 0.0
        shower_iter = run8.iter_showers(n_showers=summary._c8_shower_count(cher.parent))
    else:
        raise ValueError(f"unknown code {code!r}")

    rows: list[dict[str, Any]] = []
    acc: dict[tuple, dict[str, np.ndarray]] = {}
    for shower in shower_iter:
        sid = block * block_size + shower.shower_index
        rows += shower_rows(
            shower,
            code=code,
            case_id=case_id,
            block=block,
            shower_id=sid,
            telescopes=telescopes,
            axis=axis,
            pointing=pointing,
            shift_ns=shift,
            hist_edges_=edges,
            hist_acc=acc,
        )
    if not rows:
        raise ValueError(f"no showers found for {code} in block {block}")
    hist = _hist_rows(acc, edges, code=code, case_id=case_id, block=block)
    return write_lightpool(out_dir, rows, hist)


# ---- compare --------------------------------------------------------------------------
@dataclass
class LPCode:
    """Rows of one code, showers indexed 0..N-1 (sorted shower ids)."""

    code: str
    n: int
    sidx: np.ndarray
    photons: np.ndarray
    density: np.ndarray
    valid: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    rp: np.ndarray
    rg: np.ndarray
    az: np.ndarray
    q: dict[str, np.ndarray] = field(default_factory=dict)


def load_lightpool(code: str, paths: Sequence[str | Path], case_id: str) -> LPCode:
    import pyarrow.parquet as pq

    if not paths:
        raise ValueError(f"no light-pool tables given for {code}")
    cols = [
        "code",
        "case_id",
        "shower_id",
        "reuse_id",
        "tel_id",
        "gx_m",
        "gy_m",
        "r_plane_m",
        "photons",
        "density_m2",
        *(_QUANT_SRC[k] for k in QUANT_KEYS),
    ]
    parts: list[dict[str, np.ndarray]] = []
    owner: dict[int, Path] = {}
    for p in paths:
        p = Path(p)
        t = pq.read_table(str(p), columns=cols)
        d = {c: t.column(c).to_numpy(zero_copy_only=False) for c in cols}
        keep = d["code"] == code
        if not np.any(keep):
            raise ValueError(f"{p} contains no rows of code {code}")
        d = {k: v[keep] for k, v in d.items()}
        if np.any(d["case_id"] != case_id):
            raise ValueError(f"{p} has case_id other than {case_id}")
        keys = set(
            zip(d["shower_id"].tolist(), d["reuse_id"].tolist(), d["tel_id"].tolist())
        )
        if len(keys) != d["shower_id"].size:
            raise ValueError(f"duplicate (shower, reuse, telescope) rows in {p}")
        for s in {int(x) for x in d["shower_id"]}:
            if s in owner and owner[s] != p:
                raise ValueError(f"duplicate shower {code}:{s} in {owner[s]} and {p}")
            owner[s] = p
        parts.append(d)
    cat = {k: np.concatenate([d[k] for d in parts]) for k in cols}
    sids = np.array(sorted(owner), dtype=np.int64)
    pos = {int(s): i for i, s in enumerate(sids)}
    sidx = np.array([pos[int(s)] for s in cat["shower_id"]], dtype=np.int64)
    photons = cat["photons"].astype(np.float64)
    density = cat["density_m2"].astype(np.float64)
    q = {k: cat[_QUANT_SRC[k]].astype(np.float64) for k in QUANT_KEYS}
    finite = np.ones(photons.shape, dtype=bool)
    for k in QUANT_KEYS:
        finite &= np.isfinite(q[k])
    valid = (photons > 0) & finite & np.isfinite(density)
    gx = cat["gx_m"].astype(np.float64)
    gy = cat["gy_m"].astype(np.float64)
    return LPCode(
        code=code,
        n=int(sids.size),
        sidx=sidx,
        photons=photons,
        density=density,
        valid=valid,
        gx=gx,
        gy=gy,
        rp=cat["r_plane_m"].astype(np.float64),
        rg=np.hypot(gx, gy),
        az=np.degrees(np.arctan2(gy, gx)) % 360.0,
        q=q,
    )


def _sum(d: LPCode, mask: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.bincount(d.sidx[mask], weights=values[mask], minlength=d.n).astype(
        np.float64
    )


def aggregate(d: LPCode, masks: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Per-shower sums (N, K) over rows of each bin mask."""
    k_bins = len(masks)
    out = {
        "dens_sum": np.zeros((d.n, k_bins)),
        "dens_cnt": np.zeros((d.n, k_bins)),
        "ph": np.zeros((d.n, k_bins)),
    }
    for q in QUANT_KEYS:
        out[f"w_{q}"] = np.zeros((d.n, k_bins))
    ones = np.ones_like(d.density)
    for j, m in enumerate(masks):
        mv = m & d.valid
        out["dens_sum"][:, j] = _sum(d, m, d.density)
        out["dens_cnt"][:, j] = _sum(d, m, ones)
        out["ph"][:, j] = _sum(d, mv, d.photons)
        for q in QUANT_KEYS:
            out[f"w_{q}"][:, j] = _sum(
                d, mv, d.photons * np.where(d.valid, d.q[q], 0.0)
            )
    return out


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


def _mean_of(s: Sequence[np.ndarray]) -> np.ndarray:
    return _ratio(s[0], s[1])


def ellipticity_moments(d: LPCode, rmax: float) -> np.ndarray:
    """Per-shower [sum w, sum w x^2, sum w y^2, sum w x y] with w = density, r_ground < rmax."""
    m = d.rg < rmax
    w = d.density
    cols = [w, w * d.gx**2, w * d.gy**2, w * d.gx * d.gy]
    return np.stack([_sum(d, m, c) for c in cols], axis=1)


def ellipticity_of(s: Sequence[np.ndarray]) -> float:
    sw, sxx, syy, sxy = (float(v) for v in s[0])
    den = sxx + syy
    if sw <= 0 or den <= 0:
        return float("nan")
    return math.sqrt((sxx - syy) ** 2 + 4.0 * sxy**2) / den


def _bootstrap_indices(n: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, n, size=(BOOTSTRAP_B, n))


def _interval(
    stat: Callable[[list[np.ndarray], list[np.ndarray] | None], np.ndarray],
    a_mats: list[np.ndarray],
    a_idx: np.ndarray,
    b_mats: list[np.ndarray] | None = None,
    b_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point value and 95 % percentile interval over shower bootstrap resamples.

    ``a`` is the C8 (or single) code, ``b`` the C7 reference when given. ``stat(sa, sb)``
    gets the summed per-bin vectors of each code (``sb`` None for one code).
    """
    na = a_mats[0].shape[0]
    sa = [m.sum(axis=0) for m in a_mats]
    sb = [m.sum(axis=0) for m in b_mats] if b_mats is not None else None
    value = np.atleast_1d(stat(sa, sb)).astype(np.float64)
    reps = np.empty((BOOTSTRAP_B, value.size))
    nb = b_mats[0].shape[0] if b_mats is not None else 0
    for i in range(BOOTSTRAP_B):
        ca = np.bincount(a_idx[i], minlength=na).astype(np.float64)
        ra = [ca @ m for m in a_mats]
        rb = None
        if b_mats is not None:
            cb = np.bincount(b_idx[i], minlength=nb).astype(np.float64)
            rb = [cb @ m for m in b_mats]
        reps[i] = np.atleast_1d(stat(ra, rb))
    lo = np.full(value.size, np.nan)
    hi = np.full(value.size, np.nan)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(value.size):
            if np.any(np.isfinite(reps[:, j])):
                lo[j], hi[j] = np.nanpercentile(reps[:, j], CONFIDENCE)
    return value, lo, hi


def _entry(metric: str, bin_: dict, v: float, lo: float, hi: float, n7: int, n8: int):
    def fin(x):
        x = float(x)
        return x if math.isfinite(x) else None

    return {
        "metric": metric,
        "bin": bin_,
        "value": fin(v),
        "lo": fin(lo),
        "hi": fin(hi),
        "n_c7": n7,
        "n_c8": n8,
    }


def _emit_pair(
    out: list[dict],
    metric: str,
    stat: Callable,
    keys: list[str],
    a8: dict[str, np.ndarray],
    a7: dict[str, np.ndarray],
    idx8: np.ndarray,
    idx7: np.ndarray,
    bins: list[dict],
    n7: int,
    n8: int,
) -> None:
    v, lo, hi = _interval(
        stat,
        [a8[k] for k in keys],
        idx8,
        [a7[k] for k in keys],
        idx7,
    )
    for j, b in enumerate(bins):
        out.append(_entry(metric, b, v[j], lo[j], hi[j], n7, n8))


def _emit_single(
    out: list[dict],
    metric: str,
    stat: Callable,
    keys: list[str],
    a: dict[str, np.ndarray],
    idx: np.ndarray,
    bins: list[dict],
    n7: int,
    n8: int,
) -> None:
    v, lo, hi = _interval(stat, [a[k] for k in keys], idx)
    for j, b in enumerate(bins):
        out.append(_entry(metric, b, v[j], lo[j], hi[j], n7, n8))


# keys of the mean (photon-weighted) and of the density mean
_DENS = ["dens_sum", "dens_cnt"]


def _mean_keys(q: str) -> list[str]:
    return [f"w_{q}", "ph"]


def _ratio_stat(keys: list[str]):
    return lambda sa, sb: _ratio(_mean_of(sa), _mean_of(sb))


def _diff_stat(keys: list[str]):
    return lambda sa, sb: _mean_of(sa) - _mean_of(sb)


def _value_stat(keys: list[str]):
    return lambda sa, sb: _mean_of(sa)


def _plane_bin(lo: float, hi: float) -> dict:
    return {"r_lo_m": lo, "r_hi_m": hi, "az_lo_deg": 0.0, "az_hi_deg": 360.0}


def _az_bin(rlo: float, rhi: float, alo: float, ahi: float) -> dict:
    return {"r_lo_m": rlo, "r_hi_m": rhi, "az_lo_deg": alo, "az_hi_deg": ahi}


def compare_lightpool(
    case: dict[str, Any],
    paths: Sequence[str | Path],
    ref_code: str = "c7",
    test_code: str = "c8",
) -> list[dict[str, Any]]:
    """All ``lp_`` metric rows (see module docstring); ratios and differences are test - ref."""
    cfg = lp_config(case)
    case_id = str(case["id"])
    c7 = load_lightpool(ref_code, paths, case_id)
    c8 = load_lightpool(test_code, paths, case_id)
    n7, n8 = c7.n, c8.n
    idx7 = _bootstrap_indices(n7)
    idx8 = _bootstrap_indices(n8)
    out: list[dict[str, Any]] = []

    # --- shower-plane radial bins
    pb = radial_bins(cfg["radial_edges_m"])
    p_bins = [_plane_bin(lo, hi) for lo, hi in pb]
    pm7 = [(c7.rp >= lo) & (c7.rp < hi) for lo, hi in pb]
    pm8 = [(c8.rp >= lo) & (c8.rp < hi) for lo, hi in pb]
    a7p, a8p = aggregate(c7, pm7), aggregate(c8, pm8)
    _radial_block(out, "lp_", a8p, a7p, idx8, idx7, p_bins, n7, n8, ground=False)

    # --- ground radial bins (density only)
    gb = radial_bins(cfg["ground_edges_m"])
    g_bins = [_plane_bin(lo, hi) for lo, hi in gb]
    gm7 = [(c7.rg >= lo) & (c7.rg < hi) for lo, hi in gb]
    gm8 = [(c8.rg >= lo) & (c8.rg < hi) for lo, hi in gb]
    a7g, a8g = aggregate(c7, gm7), aggregate(c8, gm8)
    _emit_pair(
        out,
        "lp_density_ratio_ground",
        _ratio_stat(_DENS),
        _DENS,
        a8g,
        a7g,
        idx8,
        idx7,
        g_bins,
        n7,
        n8,
    )
    _emit_single(
        out,
        "lp_density_ground_c7",
        _value_stat(_DENS),
        _DENS,
        a7g,
        idx7,
        g_bins,
        n7,
        n8,
    )
    _emit_single(
        out,
        "lp_density_ground_c8",
        _value_stat(_DENS),
        _DENS,
        a8g,
        idx8,
        g_bins,
        n7,
        n8,
    )

    # --- azimuthal profiles at fixed ground r
    if cfg["az_r_ranges_m"]:
        az_edges = azimuth_bins(cfg["az_bins"])
        ab, am7, am8 = [], [], []
        for rlo, rhi in cfg["az_r_ranges_m"]:
            for alo, ahi in az_edges:
                ab.append(_az_bin(rlo, rhi, alo, ahi))
                am7.append(
                    (c7.rg >= rlo) & (c7.rg < rhi) & (c7.az >= alo) & (c7.az < ahi)
                )
                am8.append(
                    (c8.rg >= rlo) & (c8.rg < rhi) & (c8.az >= alo) & (c8.az < ahi)
                )
        aa7, aa8 = aggregate(c7, am7), aggregate(c8, am8)
        _emit_pair(
            out,
            "lp_density_ratio_az",
            _ratio_stat(_DENS),
            _DENS,
            aa8,
            aa7,
            idx8,
            idx7,
            ab,
            n7,
            n8,
        )
        _emit_single(
            out, "lp_density_az_c7", _value_stat(_DENS), _DENS, aa7, idx7, ab, n7, n8
        )
        _emit_single(
            out, "lp_density_az_c8", _value_stat(_DENS), _DENS, aa8, idx8, ab, n7, n8
        )
        tk = _mean_keys("t_mean")
        _emit_pair(
            out,
            "lp_t_mean_diff_az_ns",
            _diff_stat(tk),
            tk,
            aa8,
            aa7,
            idx8,
            idx7,
            ab,
            n7,
            n8,
        )

    # --- ellipticity of the ground density (whole sample)
    rmax = cfg["ellipticity_r_max_m"]
    e7 = ellipticity_moments(c7, rmax)
    e8 = ellipticity_moments(c8, rmax)
    whole = [{}]
    _emit_single(
        out,
        "lp_ellipticity_c7",
        lambda sa, sb: np.array([ellipticity_of(sa)]),
        ["m"],
        {"m": e7},
        idx7,
        whole,
        n7,
        n8,
    )
    _emit_single(
        out,
        "lp_ellipticity_c8",
        lambda sa, sb: np.array([ellipticity_of(sa)]),
        ["m"],
        {"m": e8},
        idx8,
        whole,
        n7,
        n8,
    )
    _emit_pair(
        out,
        "lp_ellipticity_diff",
        lambda sa, sb: np.array([ellipticity_of(sa) - ellipticity_of(sb)]),
        ["m"],
        {"m": e8},
        {"m": e7},
        idx8,
        idx7,
        whole,
        n7,
        n8,
    )
    return out


def _radial_block(
    out: list[dict],
    prefix: str,
    a8: dict[str, np.ndarray],
    a7: dict[str, np.ndarray],
    idx8: np.ndarray,
    idx7: np.ndarray,
    bins: list[dict],
    n7: int,
    n8: int,
    ground: bool,
) -> None:
    """Shower-plane radial metrics: ratios, differences and per-code values."""
    # density
    _emit_pair(
        out,
        prefix + "density_ratio",
        _ratio_stat(_DENS),
        _DENS,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    _emit_single(
        out, prefix + "density_c7", _value_stat(_DENS), _DENS, a7, idx7, bins, n7, n8
    )
    _emit_single(
        out, prefix + "density_c8", _value_stat(_DENS), _DENS, a8, idx8, bins, n7, n8
    )
    # time
    tm, tr = _mean_keys("t_mean"), _mean_keys("t_rms")
    _emit_pair(
        out,
        prefix + "t_mean_diff_ns",
        _diff_stat(tm),
        tm,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    _emit_pair(
        out,
        prefix + "t_rms_ratio",
        _ratio_stat(tr),
        tr,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    for q, name in (("t_q10", "t_q10_diff_ns"), ("t_q90", "t_q90_diff_ns")):
        k = _mean_keys(q)
        _emit_pair(
            out, prefix + name, _diff_stat(k), k, a8, a7, idx8, idx7, bins, n7, n8
        )
    for q, c in (("t_mean", "t_mean"), ("t_rms", "t_rms")):
        k = _mean_keys(q)
        _emit_single(out, f"{prefix}{c}_c7", _value_stat(k), k, a7, idx7, bins, n7, n8)
        _emit_single(out, f"{prefix}{c}_c8", _value_stat(k), k, a8, idx8, bins, n7, n8)
    # angle
    ak, wk, pk = _mean_keys("ang_ax"), _mean_keys("ang_w"), _mean_keys("ang_pt")
    _emit_pair(
        out,
        prefix + "angle_mean_diff_deg",
        _diff_stat(ak),
        ak,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    _emit_pair(
        out,
        prefix + "angle_width68_ratio",
        _ratio_stat(wk),
        wk,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    _emit_pair(
        out,
        prefix + "angle_point_mean_diff_deg",
        _diff_stat(pk),
        pk,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    for k, name in ((ak, "angle_mean"), (wk, "angle_width68")):
        _emit_single(
            out, f"{prefix}{name}_c7", _value_stat(k), k, a7, idx7, bins, n7, n8
        )
        _emit_single(
            out, f"{prefix}{name}_c8", _value_stat(k), k, a8, idx8, bins, n7, n8
        )
    # emission height
    zk = _mean_keys("zem")
    _emit_pair(
        out,
        prefix + "emission_height_diff_m",
        _diff_stat(zk),
        zk,
        a8,
        a7,
        idx8,
        idx7,
        bins,
        n7,
        n8,
    )
    _emit_single(
        out, prefix + "emission_height_c7", _value_stat(zk), zk, a7, idx7, bins, n7, n8
    )
    _emit_single(
        out, prefix + "emission_height_c8", _value_stat(zk), zk, a8, idx8, bins, n7, n8
    )


def write_metrics(
    path: str | Path,
    case_id: str,
    entries: list[dict[str, Any]],
    append: bool = False,
) -> Path:
    """Write metrics.json; with ``append``, keep the existing rows that are not ``lp_``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if append and path.exists():
        data = json.loads(path.read_text())
        old = data["metrics"] if isinstance(data, dict) and "metrics" in data else data
        rows = [r for r in old if not str(r.get("metric", "")).startswith("lp_")]
    rows += entries
    path.write_text(json.dumps({"case_id": case_id, "metrics": rows}, indent=1) + "\n")
    return path


def run_compare(
    case: dict[str, Any],
    paths: Sequence[str | Path],
    out: str | Path,
    *,
    append: bool = False,
    ref_code: str = "c7",
    test_code: str = "c8",
) -> Path:
    entries = compare_lightpool(case, paths, ref_code, test_code)
    return write_metrics(out, str(case["id"]), entries, append)


# ---- CLI --------------------------------------------------------------------------------
def _load_case_arg(arg: Path) -> dict[str, Any]:
    if arg.is_file():
        return json.loads(arg.read_text())
    from .cards import find_case

    repo = Path(__file__).resolve().parents[2]
    return json.loads(find_case(str(arg), repo / "cases").read_text())


def main(argv: list[str] | None = None) -> int:
    """``c8val lightpool summarize|compare`` (argv after the ``lightpool`` word)."""
    argv = list(argv or [])
    if not argv or argv[0] not in ("summarize", "compare"):
        print("usage: c8val lightpool {summarize,compare} ...")
        return 2
    if argv[0] == "summarize":
        ap = argparse.ArgumentParser(prog="c8val lightpool summarize")
        ap.add_argument("--code", required=True)
        ap.add_argument("--run-dir", required=True, type=Path)
        ap.add_argument("--case", required=True, type=Path)
        ap.add_argument("--block", required=True, type=int)
        ap.add_argument("--out", required=True, type=Path)
        args = ap.parse_args(argv[1:])
        case = _load_case_arg(args.case)
        out = args.out.parent if args.out.suffix == ".parquet" else args.out
        lp, hp = summarize(args.code, args.run_dir, case, args.block, out)
        print(f"wrote {lp}")
        print(f"wrote {hp}")
        return 0
    ap = argparse.ArgumentParser(prog="c8val lightpool compare")
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--lightpool", required=True, nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--ref-code", default="c7")
    ap.add_argument("--test-code", default="c8")
    args = ap.parse_args(argv[1:])
    case = _load_case_arg(args.case)
    out = run_compare(
        case,
        args.lightpool,
        args.out,
        append=args.append,
        ref_code=args.ref_code,
        test_code=args.test_code,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
