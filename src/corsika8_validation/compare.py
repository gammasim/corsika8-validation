"""Compare merged CORSIKA7 and CORSIKA8 summary tables and write metrics.json.

Metrics (each bin gives one entry ``{"metric","bin","value","lo","hi","n_c7","n_c8"}``):

* ``density_ratio``: mean density C8 / C7 per radial bin (case analysis.radial_edges_m,
  radial distance of the telescope from the core in the shower plane) and per azimuth bin
  (analysis.azimuth_bins, azimuth around the shower axis, 0 deg = projection of north).
  The mean is over all rows (shower, reuse, telescope) in the bin.
* ``t_mean_diff_ns``: C8 - C7 photon-weighted mean time per radial bin.
* ``t_rms_ratio``: C8 / C7 photon-weighted rms time per radial bin.
* ``xmax_diff_gcm2``: mean Xmax C8 - C7 over showers (bin null).
* ``light_ratio``: mean total photons per shower C8 / C7 (all telescopes; reuses averaged),
  bin null.

Bins: ``{"r_lo_m", "r_hi_m", "az_lo_deg", "az_hi_deg"}``; null means unbounded.

Uncertainties: 95 % percentile bootstrap over showers, B = 2000, fixed seed. Whole showers
(all reuses and telescopes) are resampled; C7 and C8 are resampled independently.

Duplicate (code, shower_id) across the inputs is an error.

CLI: ``c8val compare --case CASE.json --c7 PATHS... --c8 PATHS... --out metrics.json``.
``main`` takes the arguments after the ``compare`` word. Inputs are summary.parquet
files; a showers.parquet in the same directory supplies Xmax (NaN if absent).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .readers import shower_direction

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261213
CONFIDENCE = (2.5, 97.5)


@dataclass
class CodeData:
    """Rows and per-shower values of one code, showers indexed 0..N-1 in sorted id order."""

    code: str
    shower_ids: np.ndarray  # (N,)
    sidx: np.ndarray  # per row: shower index
    reuse_id: np.ndarray
    tel_x: np.ndarray
    tel_y: np.ndarray
    tel_z: np.ndarray
    off_x: np.ndarray
    off_y: np.ndarray
    photons: np.ndarray
    density: np.ndarray
    t_mean: np.ndarray
    t_rms: np.ndarray
    xmax: np.ndarray  # (N,) NaN when unknown
    n_reuse: np.ndarray  # (N,)

    @property
    def n_showers(self) -> int:
        return int(self.shower_ids.size)


def _read_parquet(path: Path, columns: list[str]) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    t = pq.read_table(str(path), columns=columns)
    return {c: t.column(c).to_numpy(zero_copy_only=False) for c in columns}


def _check_unique(key_pairs: list[tuple[str, int]], sources: list[int]) -> None:
    seen: dict[tuple[str, int], int] = {}
    for (code, sid), src in zip(key_pairs, sources):
        prev = seen.get((code, sid))
        if prev is not None and prev != src:
            raise ValueError(f"duplicate shower {code}:{sid} in {prev} and {src}")
        seen[(code, sid)] = src


def load_code(code: str, paths: Sequence[str | Path], case_id: str) -> CodeData:
    """Load and check all summary tables of one code (duplicates are rejected)."""
    if not paths:
        raise ValueError(f"no {code} summary tables given")
    cols = [
        "code",
        "case_id",
        "shower_id",
        "reuse_id",
        "tel_id",
        "tel_x_m",
        "tel_y_m",
        "tel_z_m",
        "offset_x_m",
        "offset_y_m",
        "photons",
        "density_m2",
        "t_mean_ns",
        "t_rms_ns",
    ]
    parts: list[dict[str, np.ndarray]] = []
    src_of_row: list[int] = []
    shower_src: list[int] = []
    shower_key: list[tuple[str, int]] = []
    shower_xmax: dict[tuple[str, int], float] = {}
    for i, p in enumerate(paths):
        p = Path(p)
        d = _read_parquet(p, cols)
        # merged tables hold all codes of a case: keep the requested one
        keep = d["code"] == code
        if not np.any(keep):
            raise ValueError(f"{p} contains no rows of code {code}")
        d = {k: v[keep] for k, v in d.items()}
        if np.any(d["case_id"] != case_id):
            raise ValueError(f"{p} has case_id other than {case_id}")
        # duplicate rows within one file: same (shower, reuse, telescope) twice
        keys = set(
            zip(d["shower_id"].tolist(), d["reuse_id"].tolist(), d["tel_id"].tolist())
        )
        if len(keys) != d["shower_id"].size:
            raise ValueError(f"duplicate (shower, reuse, telescope) rows in {p}")
        parts.append(d)
        src_of_row.extend([i] * d["shower_id"].size)
        sids = sorted(set(d["shower_id"].tolist()))
        shower_key.extend((code, int(s)) for s in sids)
        shower_src.extend([i] * len(sids))
        sh_path = p.with_name("showers.parquet")
        if sh_path.exists():
            sh = _read_parquet(sh_path, ["code", "shower_id", "xmax_gcm2"])
            for c, s, x in zip(sh["code"], sh["shower_id"], sh["xmax_gcm2"]):
                if c == code:
                    shower_xmax[(code, int(s))] = float(x)
    _check_unique(shower_key, shower_src)

    cat = {k: np.concatenate([d[k] for d in parts]) for k in cols}
    shower_ids = np.array(sorted({int(s) for s in cat["shower_id"]}), dtype=np.int64)
    pos = {int(s): i for i, s in enumerate(shower_ids)}
    sidx = np.array([pos[int(s)] for s in cat["shower_id"]], dtype=np.int64)
    n = shower_ids.size
    n_reuse = np.zeros(n, dtype=np.int64)
    np.maximum.at(n_reuse, sidx, cat["reuse_id"].astype(np.int64) + 1)
    xmax = np.array(
        [shower_xmax.get((code, int(s)), float("nan")) for s in shower_ids],
        dtype=np.float64,
    )
    return CodeData(
        code=code,
        shower_ids=shower_ids,
        sidx=sidx,
        reuse_id=cat["reuse_id"].astype(np.int64),
        tel_x=cat["tel_x_m"].astype(np.float64),
        tel_y=cat["tel_y_m"].astype(np.float64),
        tel_z=cat["tel_z_m"].astype(np.float64),
        off_x=cat["offset_x_m"].astype(np.float64),
        off_y=cat["offset_y_m"].astype(np.float64),
        photons=cat["photons"].astype(np.float64),
        density=cat["density_m2"].astype(np.float64),
        t_mean=cat["t_mean_ns"].astype(np.float64),
        t_rms=cat["t_rms_ns"].astype(np.float64),
        xmax=xmax,
        n_reuse=n_reuse,
    )


def row_geometry(d: CodeData, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shower-plane distance from the core [m] and azimuth around the axis [deg, 0..360).

    Telescope centre relative to the core: configured position plus array offset.
    Azimuth basis: e1 = projection of north (x) on the shower plane, e2 = a x e1.
    """
    a = direction
    v = np.stack([d.tel_x + d.off_x, d.tel_y + d.off_y, d.tel_z], axis=1)
    along = v @ a
    perp = v - along[:, None] * a[None, :]
    r = np.linalg.norm(perp, axis=1)
    xh = np.array([1.0, 0.0, 0.0])
    e1 = xh - (xh @ a) * a
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    az = np.degrees(np.arctan2(v @ e2, v @ e1)) % 360.0
    return r, az


def radial_bins(edges: Sequence[float]) -> list[tuple[float, float]]:
    e = [float(x) for x in edges]
    if len(e) < 2 or any(b <= a for a, b in itertools.pairwise(e)):
        raise ValueError(f"radial_edges_m must be increasing with >= 2 values: {edges}")
    return list(itertools.pairwise(e))


def azimuth_bins(n: int) -> list[tuple[float, float]]:
    if n < 1:
        raise ValueError("azimuth_bins must be >= 1")
    e = np.linspace(0.0, 360.0, n + 1)
    return [(float(a), float(b)) for a, b in itertools.pairwise(e)]


def _bin_dict(kind: str, lo: float, hi: float) -> dict[str, float | None]:
    if kind == "r":
        return {"r_lo_m": lo, "r_hi_m": hi, "az_lo_deg": 0.0, "az_hi_deg": 360.0}
    return {"r_lo_m": None, "r_hi_m": None, "az_lo_deg": lo, "az_hi_deg": hi}


def _mask(kind: str, lo: float, hi: float, r: np.ndarray, az: np.ndarray) -> np.ndarray:
    if kind == "r":
        return (r >= lo) & (r < hi)
    return (az >= lo) & (az < hi)


def _sum_per_shower(
    sidx: np.ndarray, values: np.ndarray, mask: np.ndarray, n: int
) -> np.ndarray:
    return np.bincount(sidx[mask], weights=values[mask], minlength=n).astype(np.float64)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


def _bootstrap_indices(n8: int, n7: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx8 = rng.integers(0, n8, size=(BOOTSTRAP_B, n8))
    idx7 = rng.integers(0, n7, size=(BOOTSTRAP_B, n7))
    return idx8, idx7


def _metric_values(
    stat: Callable[[list[np.ndarray], list[np.ndarray]], np.ndarray],
    mats8: list[np.ndarray],
    mats7: list[np.ndarray],
    idx8: np.ndarray,
    idx7: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point value and 95 % percentile interval of ``stat`` over shower bootstrap resamples.

    mats: per-shower aggregates (N, K). A resample with counts c gives sums c @ M.
    """
    n8, n7 = mats8[0].shape[0], mats7[0].shape[0]
    value = stat([m.sum(axis=0) for m in mats8], [m.sum(axis=0) for m in mats7])
    reps = np.empty((BOOTSTRAP_B, value.size), dtype=np.float64)
    for b in range(BOOTSTRAP_B):
        c8 = np.bincount(idx8[b], minlength=n8).astype(np.float64)
        c7 = np.bincount(idx7[b], minlength=n7).astype(np.float64)
        reps[b] = stat([c8 @ m for m in mats8], [c7 @ m for m in mats7])
    lo = np.full(value.size, np.nan)
    hi = np.full(value.size, np.nan)
    with warnings.catch_warnings():  # bins without rows are all-NaN by design
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(value.size):
            if np.any(np.isfinite(reps[:, j])):
                lo[j], hi[j] = np.nanpercentile(reps[:, j], CONFIDENCE)
    return value, lo, hi


def _entry(
    metric: str, bin_: dict | None, value: float, lo: float, hi: float, n7: int, n8: int
) -> dict:
    return {
        "metric": metric,
        "bin": {} if bin_ is None else bin_,
        "value": _finite(value),
        "lo": _finite(lo),
        "hi": _finite(hi),
        "n_c7": n7,
        "n_c8": n8,
    }


def _finite(x: float) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _per_row_aggregates(
    d: CodeData, r: np.ndarray, az: np.ndarray, kind: str, bins
) -> dict[str, np.ndarray]:
    n = d.n_showers
    dens_sum, dens_cnt, tw, ph, tr = [], [], [], [], []
    valid = (d.photons > 0) & np.isfinite(d.t_mean) & np.isfinite(d.t_rms)
    for lo, hi in bins:
        m = _mask(kind, lo, hi, r, az)
        dens_sum.append(_sum_per_shower(d.sidx, d.density, m, n))
        dens_cnt.append(_sum_per_shower(d.sidx, np.ones_like(d.density), m, n))
        mv = m & valid
        ph.append(_sum_per_shower(d.sidx, d.photons, mv, n))
        tw.append(_sum_per_shower(d.sidx, d.photons * d.t_mean, mv, n))
        tr.append(_sum_per_shower(d.sidx, d.photons * d.t_rms, mv, n))
    stack = lambda xs: np.stack(xs, axis=1) if xs else np.zeros((n, 0))
    return {
        "dens_sum": stack(dens_sum),
        "dens_cnt": stack(dens_cnt),
        "ph": stack(ph),
        "tw": stack(tw),
        "tr": stack(tr),
    }


def paired_metrics(ref: CodeData, test: CodeData) -> list[dict[str, Any]]:
    """Row-by-row differences for runs with the same seeds (e.g. two builds of one code).

    Rows are matched by (shower_id, reuse_id, tel_id-equivalent position). Returns
    ``paired_density_rel_diff_max`` and ``paired_t_mean_absdiff_max_ns`` (lo = hi = value),
    or nothing when the shower ids differ (independent samples).
    """
    if ref.shower_ids.size == 0 or not np.array_equal(ref.shower_ids, test.shower_ids):
        return []

    def keyed(d: CodeData) -> dict[tuple, tuple[float, float]]:
        sid = d.shower_ids[d.sidx]
        return {
            (int(s), int(r), float(x), float(y)): (float(den), float(t))
            for s, r, x, y, den, t in zip(
                sid, d.reuse_id, d.tel_x, d.tel_y, d.density, d.t_mean
            )
        }

    a, b = keyed(ref), keyed(test)
    if a.keys() != b.keys():
        return []
    rel, dt = 0.0, 0.0
    for k, (da, ta) in a.items():
        db, tb = b[k]
        if da > 0 or db > 0:
            rel = max(rel, abs(db - da) / max(da, db))
        if np.isfinite(ta) and np.isfinite(tb):
            dt = max(dt, abs(tb - ta))
        elif np.isfinite(ta) != np.isfinite(tb):
            dt = float("inf")
    n = ref.n_showers
    return [
        {
            "metric": "paired_density_rel_diff_max",
            "bin": {},
            "value": rel,
            "lo": rel,
            "hi": rel,
            "n_c7": n,
            "n_c8": n,
        },
        {
            "metric": "paired_t_mean_absdiff_max_ns",
            "bin": {},
            "value": _finite(dt),
            "lo": _finite(dt),
            "hi": _finite(dt),
            "n_c7": n,
            "n_c8": n,
        },
    ]


def compute_metrics(
    c7: CodeData, c8: CodeData, case: dict[str, Any]
) -> list[dict[str, Any]]:
    """All metric entries for the case (see module docstring)."""
    analysis = case.get("analysis", {})
    direction = shower_direction(float(case["zenith_deg"]), float(case["azimuth_deg"]))
    rbins = radial_bins(analysis["radial_edges_m"])
    abins = azimuth_bins(int(analysis.get("azimuth_bins", 1)))
    idx8, idx7 = _bootstrap_indices(c8.n_showers, c7.n_showers)
    n7, n8 = c7.n_showers, c8.n_showers

    r7, az7 = row_geometry(c7, direction)
    r8, az8 = row_geometry(c8, direction)
    a7 = _per_row_aggregates(c7, r7, az7, "r", rbins)
    a8 = _per_row_aggregates(c8, r8, az8, "r", rbins)
    aa7 = _per_row_aggregates(c7, r7, az7, "a", abins)
    aa8 = _per_row_aggregates(c8, r8, az8, "a", abins)

    entries: list[dict[str, Any]] = []

    def dens_ratio(s8, s7):
        return _ratio(_ratio(s8[0], s8[1]), _ratio(s7[0], s7[1]))

    v, lo, hi = _metric_values(
        dens_ratio,
        [a8["dens_sum"], a8["dens_cnt"]],
        [a7["dens_sum"], a7["dens_cnt"]],
        idx8,
        idx7,
    )
    for j, (blo, bhi) in enumerate(rbins):
        entries.append(
            _entry(
                "density_ratio", _bin_dict("r", blo, bhi), v[j], lo[j], hi[j], n7, n8
            )
        )

    v, lo, hi = _metric_values(
        dens_ratio,
        [aa8["dens_sum"], aa8["dens_cnt"]],
        [aa7["dens_sum"], aa7["dens_cnt"]],
        idx8,
        idx7,
    )
    for j, (blo, bhi) in enumerate(abins):
        entries.append(
            _entry(
                "density_ratio", _bin_dict("a", blo, bhi), v[j], lo[j], hi[j], n7, n8
            )
        )

    def tmean_diff(s8, s7):
        return _ratio(s8[0], s8[1]) - _ratio(s7[0], s7[1])

    v, lo, hi = _metric_values(
        tmean_diff, [a8["tw"], a8["ph"]], [a7["tw"], a7["ph"]], idx8, idx7
    )
    for j, (blo, bhi) in enumerate(rbins):
        entries.append(
            _entry(
                "t_mean_diff_ns", _bin_dict("r", blo, bhi), v[j], lo[j], hi[j], n7, n8
            )
        )

    def trms_ratio(s8, s7):
        return _ratio(_ratio(s8[0], s8[1]), _ratio(s7[0], s7[1]))

    v, lo, hi = _metric_values(
        trms_ratio, [a8["tr"], a8["ph"]], [a7["tr"], a7["ph"]], idx8, idx7
    )
    for j, (blo, bhi) in enumerate(rbins):
        entries.append(
            _entry("t_rms_ratio", _bin_dict("r", blo, bhi), v[j], lo[j], hi[j], n7, n8)
        )

    # whole-sample metrics: one "bin" (K = 1) with per-shower aggregates
    def xmax_arrays(d: CodeData):
        ok = np.isfinite(d.xmax)
        return np.stack([np.where(ok, d.xmax, 0.0), ok.astype(np.float64)], axis=1)

    x7, x8 = xmax_arrays(c7), xmax_arrays(c8)

    def xmax_diff(s8, s7):
        return np.array([_ratio(s8[0], s8[1])[0] - _ratio(s7[0], s7[1])[0]])

    v, lo, hi = _metric_values(
        xmax_diff, [x8[:, :1], x8[:, 1:]], [x7[:, :1], x7[:, 1:]], idx8, idx7
    )
    entries.append(_entry("xmax_diff_gcm2", None, v[0], lo[0], hi[0], n7, n8))

    def tot_per_shower(d: CodeData) -> np.ndarray:
        tot = np.bincount(d.sidx, weights=d.photons, minlength=d.n_showers)
        return (tot / d.n_reuse)[:, None]

    def light_ratio(s8, s7):
        return np.array([_ratio(s8[0], s8[1])[0] / _ratio(s7[0], s7[1])[0]])

    ones7 = np.ones((n7, 1))
    ones8 = np.ones((n8, 1))
    v, lo, hi = _metric_values(
        light_ratio,
        [tot_per_shower(c8), ones8],
        [tot_per_shower(c7), ones7],
        idx8,
        idx7,
    )
    entries.append(_entry("light_ratio", None, v[0], lo[0], hi[0], n7, n8))
    if c7.code.split("-")[0] == c8.code.split("-")[0]:
        # two variants of one code with the same seeds (build comparison)
        entries.extend(paired_metrics(c7, c8))
    # shower counts (exact, for completeness gates)
    for name, n in (("showers_ref", n7), ("showers_test", n8)):
        entries.append(
            {
                "metric": name,
                "bin": {},
                "value": float(n),
                "lo": float(n),
                "hi": float(n),
                "n_c7": n7,
                "n_c8": n8,
            }
        )
    return entries


def load_case(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def run_compare(
    case: dict[str, Any],
    c7_paths: Sequence[str | Path],
    c8_paths: Sequence[str | Path],
    out: str | Path,
    ref_code: str = "c7",
    test_code: str = "c8",
) -> Path:
    """Metrics of ``test_code`` against ``ref_code`` (default C8 against C7; e.g. c7 against
    c7-generic for the build comparison). Ratios are test/ref, differences test - ref."""
    c7 = load_code(ref_code, c7_paths, str(case["id"]))
    c8 = load_code(test_code, c8_paths, str(case["id"]))
    entries = compute_metrics(c7, c8, case)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"case_id": case["id"], "metrics": entries}, indent=1) + "\n"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    """``c8val compare`` (arguments after the subcommand word)."""
    ap = argparse.ArgumentParser(prog="c8val compare")
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--c7", required=True, nargs="+", type=Path)
    ap.add_argument("--c8", required=True, nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--ref-code", default="c7", help="code of the --c7 tables (default c7)"
    )
    ap.add_argument(
        "--test-code", default="c8", help="code of the --c8 tables (default c8)"
    )
    args = ap.parse_args(argv)
    out = run_compare(
        load_case(args.case), args.c7, args.c8, args.out, args.ref_code, args.test_code
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
