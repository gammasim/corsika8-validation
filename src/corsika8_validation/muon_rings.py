"""Muon impact-centred light analysis for shower cases (validation plan 3, muon rows).

Per shower, the impact is the ground point of the primary-type muon of maximum energy at the
observation level:

* C7: particle file DAT000001 of the block (ID = particle_description // 1000, 5 mu+, 6 mu-;
  x, y in cm, CORSIKA frame = validation frame, IACT impact correction off).
* C8: out/particles/particles.parquet of the block (pdg 13 mu-, -13 mu+; x, y in m).

Metrics (bootstrap over showers, each code resampled separately, see gates.bootstrap_interval):

* light_per_impact_bin_ratio: C8/C7 photon density in bins of telescope distance from the impact.
* ring_radius_ratio: photon-weighted mean distance of the light hits from the impact, C8/C7.
* ring_width_ratio: photon-weighted rms distance of the light hits, C8/C7.

Shower ids: block * block_size + i with i the 0-based shower index (C7: event_number - 1).
Usage: ``c8val muon-rings --case CASE.json --revision REV --out metrics.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .gates import DEFAULT_BOOTSTRAP, DEFAULT_SEED, bootstrap_interval


def _interval(fn, a, b, n_boot, seed):
    """Bootstrap interval, or (None, None) when too few resamples are finite (bins with
    no light in many resamples): the row is then marked underpowered."""
    try:
        return bootstrap_interval(fn, a, b, n_boot=n_boot, seed=seed)
    except ValueError:
        return None, None


from .readers import C8Run, Telescope, _c7_shower, c8_to_validation_xy

DEFAULT_RAW = "/lustre/fs24/group/cta/users/maierg/corsika8/raw"
DEFAULT_EDGES_M = (0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
# impact particle per primary: mu-/mu+ (C7 IDs 6/5, C8 pdg 13/-13); electron primaries use e- (C7 3, pdg 11)
MUON_C7_ID = {"mu-": 6, "mu+": 5, "electron": 3}
MUON_C8_PDG = {"mu-": 13, "mu+": -13, "electron": 11}


class Blocked(Exception):
    """Required raw output missing (exit code 3)."""


# ----------------------------------------------------------------- impacts


def c7_impacts(
    dat_path: str | Path, primary: str
) -> dict[int, tuple[float, float, float] | None]:
    """{event_number: (x_m, y_m, energy_gev) or None} from the C7 particle file."""
    import corsikaio

    muon_id = MUON_C7_ID[primary]
    out: dict[int, tuple[float, float, float] | None] = {}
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
        )
    return out


def c8_impacts(
    parquet_path: str | Path, primary: str
) -> dict[int, tuple[float, float, float]]:
    """{shower: (x_m, y_m, kinetic energy GeV)} of the most energetic primary-type muon."""
    import pyarrow.parquet as pq

    t = pq.read_table(
        str(parquet_path), columns=["shower", "pdg", "kinetic_energy", "x", "y"]
    ).to_pydict()
    pdg = MUON_C8_PDG[primary]
    best: dict[int, tuple[float, float, float]] = {}
    for s, p, e, x, y in zip(
        t["shower"], t["pdg"], t["kinetic_energy"], t["x"], t["y"]
    ):
        if int(p) != pdg:
            continue
        s = int(s)
        if s not in best or e > best[s][2]:
            xv, yv = c8_to_validation_xy(float(x), float(y))
            best[s] = (xv, yv, float(e))
    return best


# ----------------------------------------------------------------- light per shower


def _shower_record(
    shower,
    impact: tuple[float, float] | None,
    telescopes: Sequence[Telescope],
    edges: Sequence[float],
) -> dict[str, Any]:
    """Per-shower sums: per distance bin (photons, area) and ring sums (w, w d, w d^2)."""
    nb = len(edges) - 1
    rec: dict[str, Any] = {
        "bins": np.zeros((nb, 2)),
        "ring": np.zeros(3),
        "impact": impact,
        "photons": 0.0,
    }
    if impact is None:
        return rec
    ix, iy = impact
    for reuse in shower.reuses[:1]:
        for tel_index, b in reuse.bunches.items():
            tel = telescopes[tel_index]
            d_tel = math.hypot(tel.x_m - ix, tel.y_m - iy)
            area = math.pi * tel.r_m**2
            w = np.asarray(b.photons, dtype=float)
            rec["photons"] += float(w.sum())
            for k in range(nb):
                if edges[k] <= d_tel < edges[k + 1]:
                    rec["bins"][k] += (float(w.sum()), area)
                    break
            d = np.hypot(np.asarray(b.x_m) - ix, np.asarray(b.y_m) - iy)
            rec["ring"] += (
                float(w.sum()),
                float((w * d).sum()),
                float((w * d * d).sum()),
            )
    return rec


def _stack(records: Sequence[dict[str, Any]], key: str) -> np.ndarray:
    return np.asarray([r[key] for r in records], dtype=float)


def c7_records(
    block_dir: Path,
    primary: str,
    telescopes: Sequence[Telescope],
    edges: Sequence[float],
    block_index: int,
    block_size: int,
) -> dict[int, dict[str, Any]]:
    from .readers import C7Run

    run = C7Run(block_dir / "telescope.iact")
    tel_list = list(telescopes)
    impacts = c7_impacts(block_dir / "DAT000001", primary)
    out: dict[int, dict[str, Any]] = {}
    group: list[Any] = []
    current: Any = object()

    def flush(events: list[Any]) -> None:
        number = int(events[0].event_number)
        shower = _c7_shower(events, run.telescopes, number - 1)
        imp = impacts.get(number)
        out[block_index * block_size + number - 1] = _shower_record(
            shower, None if imp is None else (imp[0], imp[1]), tel_list, edges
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
                tel_list,
                edges,
            )
    return out


def _empty_shower(index: int):
    from .readers import ShowerLight

    return ShowerLight(code="c7", shower_index=index, reuses=[])


def c8_records(
    block_dir: Path,
    primary: str,
    telescopes: Sequence[Telescope],
    edges: Sequence[float],
    block_index: int,
    block_size: int,
) -> dict[int, dict[str, Any]]:
    cdir = block_dir / "out" / "cherenkov"
    run = C8Run(cdir, [t.z_m for t in telescopes])
    tel_list = list(telescopes)
    impacts = c8_impacts(block_dir / "out" / "particles" / "particles.parquet", primary)
    out: dict[int, dict[str, Any]] = {}
    for shower in run.iter_showers(n_showers=block_size):
        sid = block_index * block_size + shower.shower_index
        imp = impacts.get(shower.shower_index)
        out[sid] = _shower_record(
            shower, None if imp is None else (imp[0], imp[1]), tel_list, edges
        )
    for index, imp in impacts.items():
        sid = block_index * block_size + index
        if sid not in out:
            out[sid] = _shower_record(
                _empty_shower(index), (imp[0], imp[1]), tel_list, edges
            )
    return out


def _complete(block_dir: Path) -> bool:
    prov = block_dir / "provenance.json"
    if not prov.exists():
        return False
    try:
        return json.loads(prov.read_text()).get("status") == "done"
    except OSError, ValueError:
        return False


def collect(
    case: dict[str, Any], revision: str, raw: Path, edges: Sequence[float]
) -> dict[str, dict[int, dict[str, Any]]]:
    """Records per code for all complete blocks of the case."""
    case_id = case["id"]
    primary = case["primary"]
    block_size = int(case["block_size"])
    tel_cfg = case["telescopes"]
    telescopes = [
        Telescope(
            i, float(x), float(y), float(tel_cfg["z_m"]), float(tel_cfg["radius_m"])
        )
        for i, (x, y) in enumerate(zip(tel_cfg["x_m"], tel_cfg["y_m"]))
    ]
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
                        bdir, primary, telescopes, edges, block_index, block_size
                    )
                )
            else:
                records[code].update(
                    c8_records(
                        bdir, primary, telescopes, edges, block_index, block_size
                    )
                )
    return records


# ----------------------------------------------------------------- metrics


def compute_metrics(
    records: dict[str, dict[int, dict[str, Any]]],
    edges: Sequence[float],
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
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

    a7 = usable["c7"]
    a8 = usable["c8"]

    def bin_samples(recs):
        return np.array([r["bins"] for r in recs])  # (n, nbins, 2)

    b7, b8 = bin_samples(a7), bin_samples(a8)
    for k in range(len(edges) - 1):
        s7 = b7[:, k, :]
        s8 = b8[:, k, :]
        if s7[:, 0].sum() <= 0 or s8[:, 0].sum() <= 0:
            rows.append(
                {
                    "metric": "light_per_impact_bin_ratio",
                    "bin": {"d_lo_m": edges[k], "d_hi_m": edges[k + 1]},
                    "value": None,
                }
            )
            continue

        def ratio(a, b):
            return (b[:, 0].sum() / b[:, 1].sum()) / (a[:, 0].sum() / a[:, 1].sum())

        value = ratio(s7, s8)
        lo, hi = _interval(ratio, s7, s8, n_boot, seed)
        rows.append(
            {
                "metric": "light_per_impact_bin_ratio",
                "bin": {
                    "d_lo_m": edges[k],
                    "d_hi_m": edges[k + 1],
                    "photons_c7": float(s7[:, 0].sum()),
                    "photons_c8": float(s8[:, 0].sum()),
                },
                "value": float(value),
                "lo": None if lo is None else float(lo),
                "hi": None if hi is None else float(hi),
                **({"underpowered": True} if lo is None else {}),
            }
        )

    r7 = _stack(a7, "ring")
    r8 = _stack(a8, "ring")
    if r7[:, 0].sum() <= 0 or r8[:, 0].sum() <= 0:
        raise Blocked("no light on one side")

    def radius(a, b):
        return (b[:, 1].sum() / b[:, 0].sum()) / (a[:, 1].sum() / a[:, 0].sum())

    def width(a, b):
        def rms(x):
            m = x[:, 1].sum() / x[:, 0].sum()
            return math.sqrt(max(x[:, 2].sum() / x[:, 0].sum() - m * m, 0.0))

        return rms(b) / rms(a)

    lo, hi = _interval(radius, r7, r8, n_boot, seed)
    rows.append(
        {
            "metric": "ring_radius_ratio",
            "bin": {},
            "value": float(radius(r7, r8)),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            **({"underpowered": True} if lo is None else {}),
        }
    )
    lo, hi = _interval(width, r7, r8, n_boot, seed)
    rows.append(
        {
            "metric": "ring_width_ratio",
            "bin": {},
            "value": float(width(r7, r8)),
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            **({"underpowered": True} if lo is None else {}),
        }
    )
    return rows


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
        records = collect(case, args.revision, args.raw, edges)
        rows = compute_metrics(records, edges, args.bootstrap, args.seed)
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
