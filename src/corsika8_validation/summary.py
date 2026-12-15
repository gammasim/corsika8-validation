"""Per-block summary tables (summary.parquet, showers.parquet) for CORSIKA7 and CORSIKA8.

Rows follow docs/design.md ("Summary tables"): one row per shower, reuse and telescope
(empty telescopes included with photons = 0, t_mean/t_rms NaN), positions in the
validation frame (see readers.py).

Time convention (design.md): photon times are photon-weighted and relative to a plane
front moving at c along the shower axis that passes the core at t = 0:

    t_rel = t_code + shift_code - ((p - core) . a) / c

with a the unit propagation direction, p the photon position on the plane through the
telescope centre (x, y from the reader, z = telescope height), core = origin.
shift_code = 0, except C7 with a fixed-depth start (FIXCHI): (120 km - h_start) / cos(theta) / c.
C8 times are already relative to |core - injection| / c (Cherenkov.inl:398,
c8_air_shower.cpp:1069), so shift_code = 0 for C8 as well.

Density: photons / (pi r^2) with r the telescope radius. t_rms: photon-weighted rms of
t_rel. emission_alt_m: photon-weighted mean emission altitude a.s.l. area_weight: from the
reader (see readers.py).

CLI: ``c8val summarize --code c7|c8 --run-dir DIR --case CASE.json --block N --out DIR``.
``main`` takes the arguments after the ``summarize`` word.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import profiles
from .readers import (
    C_LIGHT_M_PER_NS,
    Bunches,
    C7Run,
    C8Run,
    ShowerLight,
    Telescope,
    shower_direction,
)

SUMMARY_COLUMNS = [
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
    "offset_x_m",
    "offset_y_m",
    "photons",
    "density_m2",
    "t_mean_ns",
    "t_rms_ns",
    "emission_alt_m",
    "area_weight",
]
SHOWER_COLUMNS = [
    "code",
    "case_id",
    "block",
    "shower_id",
    "xmax_gcm2",
    "nmax",
    "photons_total",
]

# altitude of the top of the atmosphere in the C7 FIXCHI time shift (design.md)
TOP_OF_ATMOSPHERE_M = 120_000.0


def c7_time_shift_ns(h_start_m: float, zenith_deg: float) -> float:
    """C7 FIXCHI time shift [ns]: (120 km - h_start) / cos(theta) / c.

    For h_start = 15001.15 m at 20 deg this is 372715.99 ns (level2-results.md).
    """
    return (
        (TOP_OF_ATMOSPHERE_M - h_start_m)
        / math.cos(math.radians(zenith_deg))
        / C_LIGHT_M_PER_NS
    )


def plane_delay_ns(
    x_m: np.ndarray, y_m: np.ndarray, z_m: float, a: np.ndarray
) -> np.ndarray:
    """(p - core) . a / c [ns] for positions p = (x, y, z) with the core at the origin."""
    return (x_m * a[0] + y_m * a[1] + z_m * a[2]) / C_LIGHT_M_PER_NS


def bunch_times_rel_ns(
    b: Bunches, direction: np.ndarray, time_shift_ns: float
) -> np.ndarray:
    """Arrival times relative to the plane front through the core (design time convention)."""
    return b.t_ns + time_shift_ns - plane_delay_ns(b.x_m, b.y_m, b.plane_z_m, direction)


def telescope_row_values(
    b: Bunches | None, tel: Telescope, direction: np.ndarray, time_shift_ns: float
) -> dict[str, float]:
    """Photons, density, t_mean, t_rms, emission altitude of one telescope and reuse."""
    if b is None or len(b) == 0:
        photons = 0.0
        t_mean = t_rms = zem = float("nan")
    else:
        w = b.photons
        photons = float(np.sum(w))
        good = (w > 0) & np.isfinite(b.t_ns)
        if photons > 0 and np.any(good):
            wg = w[good]
            t = bunch_times_rel_ns(b, direction, time_shift_ns)[good]
            tm = float(np.sum(wg * t) / np.sum(wg))
            t_mean = tm
            t_rms = float(math.sqrt(max(np.sum(wg * (t - tm) ** 2) / np.sum(wg), 0.0)))
            zem = float(np.sum(w * b.zem_m) / photons)
        else:
            t_mean = t_rms = zem = float("nan")
    area = math.pi * tel.r_m**2
    return {
        "photons": photons,
        "density_m2": photons / area,
        "t_mean_ns": t_mean,
        "t_rms_ns": t_rms,
        "emission_alt_m": zem,
    }


def shower_rows(
    shower: ShowerLight,
    *,
    case_id: str,
    block: int,
    shower_id: int,
    telescopes: tuple[Telescope, ...],
    direction: np.ndarray,
    time_shift_ns: float = 0.0,
) -> tuple[list[dict[str, Any]], float]:
    """Summary rows of one shower (all reuses and telescopes) and the total photon count."""
    rows: list[dict[str, Any]] = []
    total = 0.0
    for reuse in shower.reuses:
        for tel in telescopes:
            b = reuse.bunches.get(tel.index)
            vals = telescope_row_values(b, tel, direction, time_shift_ns)
            total += vals["photons"]
            rows.append(
                {
                    "code": shower.code,
                    "case_id": case_id,
                    "block": int(block),
                    "shower_id": int(shower_id),
                    "reuse_id": int(reuse.reuse_id),
                    "tel_id": int(tel.index),
                    "tel_x_m": tel.x_m,
                    "tel_y_m": tel.y_m,
                    "tel_z_m": tel.z_m,
                    "tel_r_m": tel.r_m,
                    "offset_x_m": reuse.offset_x_m,
                    "offset_y_m": reuse.offset_y_m,
                    "area_weight": reuse.area_weight,
                    **vals,
                }
            )
    return rows, total


def _table_from_rows(rows: list[dict[str, Any]], columns: list[str]):
    import pyarrow as pa

    int_cols = {"block", "shower_id", "reuse_id", "tel_id"}
    str_cols = {"code", "case_id"}
    data = {}
    for c in columns:
        vals = [r[c] for r in rows]
        if c in int_cols:
            data[c] = pa.array(vals, type=pa.int64())
        elif c in str_cols:
            data[c] = pa.array(vals, type=pa.string())
        else:
            data[c] = pa.array([float(v) for v in vals], type=pa.float64())
    return pa.table(data)


def write_tables(
    out_dir: str | Path, rows: list[dict[str, Any]], shower_rows_: list[dict[str, Any]]
) -> tuple[Path, Path]:
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.parquet"
    showers_path = out / "showers.parquet"
    pq.write_table(_table_from_rows(rows, SUMMARY_COLUMNS), summary_path)
    pq.write_table(_table_from_rows(shower_rows_, SHOWER_COLUMNS), showers_path)
    return summary_path, showers_path


def _case_telescopes(
    case: Mapping[str, Any],
) -> tuple[list[float], list[float], list[float], float]:
    t = case["telescopes"]
    xs = [float(v) for v in t["x_m"]]
    ys = [float(v) for v in t.get("y_m", [0.0] * len(xs))]
    z = t["z_m"]
    zs = [float(z)] * len(xs) if np.ndim(z) == 0 else [float(v) for v in z]
    return xs, ys, zs, float(t["radius_m"])


def _block_size(case: Mapping[str, Any]) -> int:
    return int(case.get("block_size", case.get("showers", 1)))


def _shower_plane_xmax(
    shower_index: int, xmax_by_index: Mapping[int, tuple[float, float]] | None
) -> tuple[float, float]:
    if xmax_by_index is None or shower_index not in xmax_by_index:
        return float("nan"), float("nan")
    return xmax_by_index[shower_index]


def _summarize(
    showers: Iterable[ShowerLight],
    *,
    code: str,
    case: Mapping[str, Any],
    block: int,
    telescopes: tuple[Telescope, ...],
    direction: np.ndarray,
    time_shift_ns: float,
    xmax_by_index: Mapping[int, tuple[float, float]] | None,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    block_size = _block_size(case)
    case_id = str(case["id"])
    rows: list[dict[str, Any]] = []
    srows: list[dict[str, Any]] = []
    for shower in showers:
        sid = block * block_size + shower.shower_index
        r, total = shower_rows(
            shower,
            case_id=case_id,
            block=block,
            shower_id=sid,
            telescopes=telescopes,
            direction=direction,
            time_shift_ns=time_shift_ns,
        )
        rows.extend(r)
        xmax, nmax = _shower_plane_xmax(shower.shower_index, xmax_by_index)
        srows.append(
            {
                "code": code,
                "case_id": case_id,
                "block": int(block),
                "shower_id": int(sid),
                "xmax_gcm2": xmax,
                "nmax": nmax,
                "photons_total": total,
            }
        )
    if not srows:
        raise ValueError(f"no showers found for {code} in block {block}")
    return write_tables(out_dir, rows, srows)


def _single(paths: list[Path], pattern: str) -> Path:
    found = sorted(paths)
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected one file matching {pattern}, found {len(found)}"
        )
    return found[0]


def _start_mode(case: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    start = dict(case.get("start", {}))
    return str(start.get("mode", "production")), start


def _c7_start_height_from_block(run_dir, case) -> float:
    """C7 start height [m] of a fixed-depth block, as C7 used it.

    The IACT header (starting_height) is the height C7 used; the provenance value is the
    harness prediction (log-thickness interpolation, about 1 m from C7 for the North profile).
    Legacy cases without an IACT file use the case height.
    """
    from eventio.iact import IACTFile  # lazy: only needed for C7 blocks

    iact = Path(run_dir) / "telescope.iact"
    if iact.exists():
        for event in IACTFile(str(iact)):
            return float(event.header["starting_height"]) / 100.0
    prov = Path(run_dir) / "provenance.json"
    if prov.exists():
        value = json.loads(prov.read_text()).get("c7_start_height_m")
        if value is not None:
            return float(value)
    if "height_m" in case.get("start", {}):
        return float(case["start"]["height_m"])
    raise ValueError(f"{run_dir}: no C7 start height (IACT header, provenance or case)")


def summarize_c7(
    run_dir: str | Path,
    case: Mapping[str, Any],
    block: int,
    out_dir: str | Path | None = None,
    *,
    h_start_m: float | None = None,
    t_first_gcm2: float | None = None,
) -> tuple[Path, Path]:
    """Write summary.parquet and showers.parquet for one CORSIKA7 block.

    ``h_start_m``: injection height for a fixed-depth start (the resolved height of the
    FIXCHI depth; required for ``start.mode == "fixed_depth"``). ``t_first_gcm2``:
    vertical thickness at the first interaction for Xmax; default: from the block's
    atmprof1.dat at the injection height (NaN Xmax if unavailable).
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir is not None else run_dir
    mode, start = _start_mode(case)
    zenith = float(case["zenith_deg"])
    azimuth = float(case["azimuth_deg"])

    shift = 0.0
    inj_m: float | None = None
    if mode == "fixed_depth":
        if h_start_m is None:
            raise ValueError(
                "fixed_depth start needs h_start_m (resolved injection height)"
            )
        shift = c7_time_shift_ns(float(h_start_m), zenith)
        inj_m = float(h_start_m)
    elif mode == "fixed_height":
        inj_m = float(start["height_m"])

    iact = _single(list(run_dir.glob("*.iact")), "*.iact")
    run = C7Run(iact)
    telescopes = run.telescopes
    # the plane delay uses the array-frame direction: the azimuth is counted from magnetic
    # north, the array x axis is at ARRANG (C8: phiRad = azimuth - arrang)
    direction = shower_direction(zenith, azimuth - float(case.get("arrang_deg", 0.0)))

    xmax_by_index: dict[int, tuple[float, float]] | None = None
    longs = list(run_dir.glob("*.long"))
    if longs:
        t_first = t_first_gcm2
        if t_first is None:
            # legacy runs copy atmprof1.dat, site runs atmosphere.dat (cards.C7_ATMOFILE_SITE)
            atm = next(
                (
                    run_dir / n
                    for n in ("atmprof1.dat", "atmosphere.dat")
                    if (run_dir / n).exists()
                ),
                run_dir / "atmprof1.dat",
            )
            if inj_m is not None and atm.exists():
                t_first = profiles.atmosphere_thickness_gcm2(atm, inj_m)
        if t_first is not None:
            res = profiles.c7_xmax_nmax(_single(longs, "*.long"), zenith, t_first)
            xmax_by_index = {i: v for i, v in enumerate(res)}

    return _summarize(
        run.iter_showers(),
        code="c7",
        case=case,
        block=block,
        telescopes=telescopes,
        direction=direction,
        time_shift_ns=shift,
        xmax_by_index=xmax_by_index,
        out_dir=out_dir,
    )


def _c8_shower_count(out_dir: Path) -> int | None:
    """Number of simulated showers from ``summary.yaml`` of a C8 output directory."""
    import yaml

    path = out_dir / "summary.yaml"
    if not path.exists():
        return None
    with open(path) as fh:
        value = (yaml.safe_load(fh) or {}).get("showers")
    return int(value) if value is not None else None


def summarize_c8(
    run_dir: str | Path,
    case: Mapping[str, Any],
    block: int,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write summary.parquet and showers.parquet for one CORSIKA8 block.

    Looks for ``out/cherenkov`` (or ``cherenkov``) under ``run_dir``. C8 Xmax comes from
    ``out/profile/profile.parquet`` when present (NaN otherwise).
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir is not None else run_dir
    cher = None
    for cand in (run_dir / "out" / "cherenkov", run_dir / "cherenkov"):
        if (cand / "light.parquet").exists():
            cher = cand
            break
    if cher is None:
        raise FileNotFoundError(f"no light.parquet under {run_dir}")
    _xs, _ys, zs, _radius = _case_telescopes(case)
    run = C8Run(cher, zs)
    telescopes = run.telescopes
    direction = shower_direction(
        float(case["zenith_deg"]),
        float(case["azimuth_deg"]) - float(case.get("arrang_deg", 0.0)),
    )

    xmax_by_index = None
    prof = cher.parent / "profile" / "profile.parquet"
    if prof.exists():
        xmax_by_index = profiles.c8_xmax_nmax(prof)

    # showers without light rows are filled in: the shower count comes from C8's summary.yaml
    n_showers = _c8_shower_count(cher.parent)
    return _summarize(
        run.iter_showers(n_showers=n_showers),
        code="c8",
        case=case,
        block=block,
        telescopes=telescopes,
        direction=direction,
        time_shift_ns=0.0,
        xmax_by_index=xmax_by_index,
        out_dir=out_dir,
    )


def _relabel(path: Path, code: str) -> None:
    """Set the code column of a written table to the code variant (e.g. c7-generic)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    idx = table.schema.get_field_index("code")
    table = table.set_column(
        idx, "code", pa.array([code] * table.num_rows, pa.string())
    )
    pq.write_table(table, path)


def main(argv: list[str] | None = None) -> int:
    """``c8val summarize`` (arguments after the subcommand word)."""
    ap = argparse.ArgumentParser(prog="c8val summarize")
    ap.add_argument(
        "--code",
        required=True,
        help="c7, c8 or a variant such as c7-generic (written to the code column)",
    )
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--block", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--h-start-m", type=float, default=None, help="C7 fixed-depth injection height"
    )
    ap.add_argument(
        "--t-first-gcm2", type=float, default=None, help="C7 Xmax reference depth"
    )
    args = ap.parse_args(argv)
    family = args.code.split("-")[0]
    if family not in ("c7", "c8"):
        ap.error(f"unknown code {args.code!r}")
    if args.case.is_file():
        case = json.loads(args.case.read_text())
    else:
        from .cards import find_case

        repo = Path(__file__).resolve().parents[2]
        case = json.loads(find_case(str(args.case), repo / "cases").read_text())
    if args.out.suffix == ".parquet":
        args.out = args.out.parent
    if (
        family == "c7"
        and args.h_start_m is None
        and case.get("start", {}).get("mode") == "fixed_depth"
    ):
        args.h_start_m = _c7_start_height_from_block(args.run_dir, case)
    if family == "c7":
        s, sh = summarize_c7(
            args.run_dir,
            case,
            args.block,
            args.out,
            h_start_m=args.h_start_m,
            t_first_gcm2=args.t_first_gcm2,
        )
    else:
        s, sh = summarize_c8(args.run_dir, case, args.block, args.out)
    if args.code != family:
        _relabel(Path(s), args.code)
        _relabel(Path(sh), args.code)
    print(f"wrote {s}")
    print(f"wrote {sh}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
