"""Write the stage-2b case and suite files (validation plan section 2b).

Usage: python scripts/make_cases_2b.py
Writes cases/tracks/*.json (controlled tracks), cases/bending/*.json (muon and electron
bending in the field, shower cases), suites/tracks.json and suites/bending.json.
Reuses plane_edges, merge_compare and count_gates from scripts/make_cases.py.

Decisions (also in the case descriptions):
* Field 0: C7 MAGNET 0 0 divides by sqrt(BX^2+BZ^2) (corsika.F:19712), so the zero field is
  [1e-3, 0] uT (the fallback in the plan), i.e. 0.001 uT along north.
* Bending telescopes: 17 spheres (r 5 m, z 5 m) along y at x = 0 and 17 along x at y = 0,
  positions -80..240 m in 20 m steps. The origin is shared, so the x line has 16 distinct spheres
  (33 telescopes).
* Electrons start like the muons (fixed depth 135.794 g/cm2 at 15001.15 m), so the starting point
  and the atmosphere are the same for all bending cases.
* Shower-to-shower C7 runs are repeated per field and per deflection limit (plan allows this).
* muon-rings writes {out}/muon-rings.json (the runner reads only {out}/metrics.json; see report).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = "/lustre/fs24/group/cta/users/maierg/corsika8"
PY = "{python}"
TRACKS = [PY, "-m", "corsika8_validation.tracks"]
MUON_RINGS = [PY, "-m", "corsika8_validation.muon_rings"]
ATMPROF = f"{DATA}/fixtures/c7dump/gamma100/atmprof1.dat"
FIXTURE_TRACKS = f"{DATA}/fixtures/tracks"
REVISION = "c8-347765a9"  # image revision of the muon runs (matches cases/shower/legacy-z20-mu*.json)
DEFAULT_DEFLECTION = 0.2


def _load_make_cases():
    spec = importlib.util.spec_from_file_location(
        "make_cases", REPO / "scripts" / "make_cases.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MC = _load_make_cases()


def _metric_gate(metric, tol, kind="ratio", select=None, unit="1"):
    gate = {"metric": metric, "kind": kind, "tol": tol, "unit": unit}
    if select is not None:
        gate["select"] = select
    return gate


# ----------------------------------------------------------------- track cases


def yield_case():
    seg = "{out}/tables/yield-threshold.csv"
    emi = "{out}/tables/yield-threshold-emission-reference.csv"
    return {
        "id": "tracks.yield-threshold",
        "name": "Yield and threshold on single tracks (e+-, mu+-, p at 2, 10, 20 km)",
        "stage": 2,
        "kind": "tracks",
        "description": "Synthetic straight tracks of 0.1 m, vertical, constant energy, at 2, 10 and 20 km, "
        "energies at 0.9, 0.99, 1.01, 1.1, 2 and 10 times the threshold energy (n from the atmprof1 n-1 "
        "column, log-linear in height). Photons per metre and cos theta_c against the analytic Frank-Tamm "
        "yield (alpha = 1/137.0359991, band 240-1000 nm). Gate: relative yield <= 1e-4 for segments away from "
        "threshold, where sin^2 theta_c > 10 (m/E)^2 (assumption, see frank_tamm.threshold_scale). The "
        "Python reference is the emitter; a C8 replay of the same table is the next step.",
        "requires": [],
        "tables": {"atmprof": ATMPROF},
        "commands": [
            {
                "name": "synth",
                "argv": TRACKS
                + ["synth", "--atmprof", ATMPROF, "--out", "{out}/tables", "--plot"],
            },
            {
                "name": "reference",
                "argv": TRACKS + ["reference", "--segments", seg, "--out", emi],
            },
            {
                "name": "compare",
                "argv": TRACKS
                + [
                    "compare-yield",
                    "--segments",
                    seg,
                    "--emission",
                    emi,
                    "--out",
                    "{out}/metrics.json",
                    "--details",
                    "{out}/yield-details.parquet",
                ],
            },
        ],
        "gates": [
            _metric_gate(
                "yield_rel_diff_max", 1e-4, kind="difference", select={"class": "away"}
            ),
        ],
        "record": [
            {"metric": "yield_rel_diff_max", "bin": {"class": "near_threshold"}},
            {"metric": "cos_theta_absdiff_max"},
            {"metric": "segments"},
        ],
    }


def split_case():
    splits = (1, 2, 10, 100)
    tabs = "{out}/tables"
    cmds = [
        {
            "name": "split",
            "argv": TRACKS
            + [
                "split",
                "--atmprof",
                ATMPROF,
                "--out",
                tabs,
                "--splits",
                *map(str, splits),
                "--particle",
                "mu+",
                "--energy-gev",
                "20",
                "--height-m",
                "10000",
                "--zenith-deg",
                "20",
                "--total-m",
                "0.5",
            ],
        }
    ]
    split_args = []
    for n in splits:
        cmds.append(
            {
                "name": f"reference-{n}",
                "argv": TRACKS
                + [
                    "reference",
                    "--segments",
                    f"{tabs}/split-{n}.csv",
                    "--out",
                    f"{tabs}/split-{n}-emission-reference.csv",
                ],
            }
        )
        split_args += [
            "--split",
            str(n),
            f"{tabs}/split-{n}.csv",
            f"{tabs}/split-{n}-emission-reference.csv",
        ]
    cmds.append(
        {
            "name": "compare",
            "argv": TRACKS
            + [
                "compare-split",
                *split_args,
                "--out",
                "{out}/metrics.json",
                "--label",
                "reference",
                "--plot",
                "{out}/split-invariance.png",
                "--parquet",
                "{out}/split-series.parquet",
            ],
        }
    )
    return {
        "id": "tracks.step-split",
        "name": "Step-split invariance: one 0.5 m mu+ track (20 GeV, 10 km, 20 deg) cut into 1, 2, 10, 100 segments",
        "stage": 2,
        "kind": "tracks",
        "description": "Total photon yield and photon-weighted ground ring radius (straight projection of each bunch "
        "to the observation plane, distance from the track's own ground impact) must not change with the number of "
        "segments: gates 1e-3 relative (plan 2b).",
        "requires": [],
        "commands": cmds,
        "gates": [
            _metric_gate("yield_rel_change", 1e-3, kind="difference"),
            _metric_gate("ring_radius_rel_change", 1e-3, kind="difference"),
        ],
        "record": [{"metric": "yield_total"}, {"metric": "ring_radius_m"}],
    }


def track_length_case():
    rp = f"{DATA}/results/replay/replay.reference-vs-c7dump-gamma100/segments"
    return {
        "id": "tracks.track-lengths",
        "name": "Photon-weighted track-length histograms, C7 against C8 (gamma 100 GeV, 20 deg)",
        "stage": 2,
        "kind": "tracks",
        "description": "Fig. 4.4 style histograms of emitting segment length by particle type, depth (atmprof "
        "X(h)) and energy. C7: one shower, emission-table photons as weights. C8: 5 showers from the all-sky "
        "single-observer segment dump (every emitting step; the cone filter accepts all steps), weights are "
        "Frank-Tamm yield times path length (no C8 emission table). Weights and counts are per shower. "
        "Recorded only. The earlier 7-telescope cone-filtered dump (fixtures/c8segdump/gamma100-z20) is a "
        "secondary comparison only.",
        "requires": [],
        "commands": [
            {
                "name": "track-lengths",
                "argv": TRACKS
                + [
                    "track-lengths",
                    "--c7-segments",
                    f"{rp}/segments.csv",
                    "--c7-emission",
                    f"{rp}/emission-c7.csv",
                    "--c8-segments",
                    f"{DATA}/fixtures/c8segdump/gamma100-z20-allsky/segments.csv",
                    "--c7-showers",
                    "1",
                    "--c8-showers",
                    "5",
                    "--atmprof",
                    ATMPROF,
                    "--out",
                    "{out}/metrics.json",
                    "--parquet",
                    "{out}/track-lengths.parquet",
                    "--plot",
                    "{out}/track-lengths.png",
                ],
            }
        ],
        "gates": [],
        "record": [
            {"metric": "track_length_mean_m"},
            {"metric": "segments_per_shower"},
            {"metric": "photons_per_shower"},
        ],
    }


def filter_case():
    return {
        "id": "tracks.filter-identity",
        "name": "Cone filter on and off: identical hit lists",
        "stage": 2,
        "kind": "tracks",
        "description": "Written hits with the cone filter audit (Cherenkov::setConeFilterAudit: rejected steps "
        "propagated and counted, not written) against the filter off (reference), RNG streams rewound per pass; "
        "the audit count must be 0. Producers in the C8 test binary: testModules CherenkovConeFilterIdentity with "
        "C8VAL_FILTER_IDENTITY_DIR (synthetic e+-, mu+- and near-threshold segments, 20 uses at a 300 m scatter "
        "radius, far observer), and [.c8val-fullreplay] with C8VAL_CONE_FILTER=audit and 0 (C7 gamma 100 GeV dump). "
        "Exact equality of the hit lists.",
        "requires": [],
        "commands": [
            {
                "name": "filter-identity",
                "argv": TRACKS
                + [
                    "filter-identity",
                    "--root",
                    f"{DATA}/results/filter-identity-c8",
                    "--out",
                    "{out}/metrics.json",
                ],
            }
        ],
        "gates": [
            {
                "metric": "filter_identity_mismatch",
                "kind": "exact",
                "expected": 0,
                "tol": 0,
                "unit": "rows",
            }
        ],
        "record": [],
    }


def full_replay_case():
    return {
        "id": "tracks.full-replay",
        "name": "Full-shower replay: C7 dump shower through the C8 emitter, propagator and observers (gamma 100 GeV, 20 deg)",
        "stage": 2,
        "kind": "tracks",
        "description": "Per telescope density (+-1 %) and photon-weighted mean time (+-0.05 ns) of C8 light from the "
        "C7 dump shower against its own C7 IACT output (plan 2b; Baack 6.3.2). Bunch-level bootstrap (one shower). "
        "C7 time zero: FIXHEI, no shift. Needs results/full-replay/gamma100/light-replay.csv (not yet produced).",
        "requires": [],
        "commands": [
            {
                "name": "full-replay",
                "argv": TRACKS
                + [
                    "full-replay",
                    "--light",
                    f"{DATA}/results/full-replay/gamma100/light-replay.csv",
                    "--iact",
                    f"{DATA}/fixtures/c7dump/gamma100/gamma100.iact",
                    "--zenith-deg",
                    "20",
                    "--azimuth-deg",
                    "0",
                    "--c7-shift-ns",
                    "0",
                    "--out",
                    "{out}/metrics.json",
                ],
            }
        ],
        "gates": [
            _metric_gate("density_ratio", 0.01),
            _metric_gate("t_mean_diff_ns", 0.05, kind="difference", unit="ns"),
        ],
        "record": [],
    }


def tracks_cases():
    return [
        ("tracks/yield-threshold.json", yield_case()),
        ("tracks/step-split.json", split_case()),
        ("tracks/track-lengths.json", track_length_case()),
        ("tracks/filter-identity.json", filter_case()),
        ("tracks/full-replay.json", full_replay_case()),
    ]


# --------------------------------------------------------------- bending cases

TELESCOPES = {
    "x_m": [0] * 17 + [v for v in range(-80, 241, 20) if v != 0],
    "y_m": list(range(-80, 241, 20)) + [0] * 16,
    "z_m": 5.0,
    "radius_m": 5.0,
}
PRIMARIES = [
    ("mu-", 8),
    ("mu-", 20),
    ("mu-", 100),
    ("mu+", 8),
    ("mu+", 20),
    ("mu+", 100),
    ("electron", 10),
]
FIELDS = {
    "zero": {"magnetic_field_ut": [1e-3, 0.0], "arrang_deg": 0.0},
    "north": {"magnetic_field_ut": [30.909, 23.409], "arrang_deg": -4.3167},
    "north-reversed": {"magnetic_field_ut": [-30.909, -23.409], "arrang_deg": -4.3167},
    "south": {"magnetic_field_ut": [20.552, -9.367], "arrang_deg": -4.533},
}
DEFLECTION_SWEEP = (0.05, 0.01, 0.001)
PARTICLE_NAME = {"mu-": "mu-", "mu+": "mu+", "electron": "e-"}


def _overrides(defl):
    return {} if defl == DEFAULT_DEFLECTION else {"c8": {"max_deflection_angle": defl}}


def _tag(defl):
    return "" if defl == DEFAULT_DEFLECTION else f"-defl{defl:g}"


def bending_case(primary, energy, field, defl, plane_edges_m):
    name = PARTICLE_NAME[primary]
    cid = f"bending.{name}{energy}-{field}{_tag(defl)}"
    f = FIELDS[field]
    desc = (
        f"{primary} {energy} GeV, 20 deg, fixed depth 135.794 g/cm2 (15001.15 m), 200 showers, legacy inputs. "
        f"Field {field}: {f['magnetic_field_ut']} uT, ARRANG {f['arrang_deg']} deg"
        + (
            ""
            if field != "zero"
            else " (fallback for 0: C7 MAGNET 0 0 divides by zero)"
        )
        + f". C8 max_deflection_angle {defl} rad (default {DEFAULT_DEFLECTION}). "
        "Telescopes: 17 spheres along y at x = 0 plus 17 along x at y = 0 (shared origin: 33 spheres). "
        "C7 is rerun for each field and deflection limit (plan: acceptable). Gates: light per impact bin "
        "+-2 %, ring radius +-1 % (muon-rings). The bending direction (sign of the impact shift) is recorded."
    )
    case = MC.shower_case(
        f"bending.{name}{energy}-{field}{_tag(defl)}",
        f"{primary} {energy} GeV bending, {field} field{_tag(defl)}",
        2,
        desc,
        primary=primary,
        energy=energy,
        start={"mode": "fixed_depth", "depth_gcm2": 135.794, "height_m": 15001.15},
        showers=200,
        block=50,
        tel=TELESCOPES,
        edges=plane_edges_m,
        overrides=_overrides(defl),
        gates=[
            _metric_gate("light_per_impact_bin_ratio", 0.02),
            _metric_gate("ring_radius_ratio", 0.01),
        ],
        record=[
            {"metric": "ring_width_ratio"},
            {"metric": "impact_x_mean_m"},
            {"metric": "impact_y_mean_m"},
        ],
    )
    case["id"] = cid
    case["magnetic_field_ut"] = f["magnetic_field_ut"]
    case["arrang_deg"] = f["arrang_deg"]
    # commands: merge, compare (as the other shower cases), then muon-rings (written to muon-rings.json)
    case["commands"] = case["commands"] + [
        {
            "name": "muon-rings",
            "argv": MUON_RINGS
            + ["--case", "{case}", "--out", "{out}/metrics.json", "--append"],
        }
    ]
    case["muon_impact_primary"] = primary
    return case


def bending_cases():
    tel = TELESCOPES
    edges = MC.plane_edges(tel, 20, 0)
    out = []
    for primary, energy in PRIMARIES:
        for field in FIELDS:
            c = bending_case(primary, energy, field, DEFAULT_DEFLECTION, edges)
            out.append((f"bending/{c['id'].split('.', 1)[1]}.json", c))
        for defl in DEFLECTION_SWEEP:
            c = bending_case(primary, energy, "north", defl, edges)
            out.append((f"bending/{c['id'].split('.', 1)[1]}.json", c))
    return out


# ----------------------------------------------------------------- write


def main() -> None:
    written: dict[str, list[str]] = {}
    for rel, case in tracks_cases() + bending_cases():
        path = REPO / "cases" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(case, indent=2) + "\n")
        written.setdefault(rel.split("/")[0], []).append(f"../cases/{rel}")
    for sid in ("tracks", "bending"):
        (REPO / "suites" / f"{sid}.json").write_text(
            json.dumps({"id": sid, "cases": written[sid]}, indent=2) + "\n"
        )
    n_bend = len(written["bending"])
    print(
        f"tracks: {len(written['tracks'])} cases; bending: {n_bend} cases, {n_bend * 200} showers per code"
    )


if __name__ == "__main__":
    main()
