"""Write the case and suite files from the validation plan (stages 1-4).

Usage: python scripts/make_cases.py   (rewrites cases/{reference,replay,shower,response}/*.json and suites/*.json;
cases/reference/smoke-g100-z20.json is written here too).
Tolerances follow project-notes .../validation-plan.md; choices not fixed there are marked "assumption" in the
case description.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = "{python}"
C8VAL = [PY, "-m", "corsika8_validation"]

LEGACY_TEL = {
    "x_m": [0, 50, 100, 150, 200, 300, -100],
    "y_m": [0] * 7,
    "z_m": 12.5,
    "radius_m": 12.5,
}
# 17 spheres of 5 m along y through the deflected muon impact (level2-results.md, mu20_scan)
MUON_TEL = {
    "x_m": [0] * 17,
    "y_m": list(range(-80, 241, 20)),
    "z_m": 5.0,
    "radius_m": 5.0,
}

PRIMARY_NAME = {"gamma": "g", "electron": "e", "mu-": "mu", "proton": "p"}


def plane_edges(tel: dict, zenith: float, azimuth: float = 0.0) -> list[float]:
    """Radial bin edges midway between the shower-plane distances of the telescopes."""
    th, ph = math.radians(zenith), math.radians(azimuth)
    a = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th))
    dist = set()
    for x, y in zip(tel["x_m"], tel["y_m"]):
        dot = x * a[0] + y * a[1]
        dist.add(round(math.sqrt(max(x * x + y * y - dot * dot, 0.0)), 1))
    d = sorted(dist)
    mids = [round(0.5 * (u + v), 1) for u, v in itertools.pairwise(d)]
    return [0.0] + mids + [round(d[-1] + max(10.0, 0.1 * d[-1]), 1)]


def merge_compare(ref: str = "c7", test: str = "c8") -> list[dict]:
    return [
        {
            "name": "merge",
            "argv": C8VAL
            + [
                "merge",
                "--case",
                "{case}",
                "--out",
                "{out}/merged",
                "--codes",
                ref,
                test,
            ],
        },
        {
            "name": "compare",
            "argv": C8VAL
            + [
                "compare",
                "--case",
                "{case}",
                "--c7",
                "{out}/merged/summary.parquet",
                "--c8",
                "{out}/merged/summary.parquet",
                "--ref-code",
                ref,
                "--test-code",
                test,
                "--out",
                "{out}/metrics.json",
            ],
        },
    ]


def count_gates(n: int) -> list[dict]:
    return [
        {"metric": m, "kind": "exact", "expected": n, "tol": 0, "unit": "showers"}
        for m in ("showers_ref", "showers_test")
    ]


def gamma_gates(edges: list[float] | None = None) -> list[dict]:
    """Gamma/electron gates; the >300 m density gate only when a bin starts at or beyond 300 m."""
    far = (
        []
        if edges is not None and not any(e >= 300 for e in edges[:-1])
        else [
            {
                "metric": "density_ratio",
                "select": {"r_min_m": 300},
                "kind": "ratio",
                "tol": 0.10,
                "unit": "1",
            }
        ]
    )
    return [
        {
            "metric": "density_ratio",
            "select": {"r_max_m": 300},
            "kind": "ratio",
            "tol": 0.05,
            "unit": "1",
        },
        *far,
        {
            "metric": "t_mean_diff_ns",
            "select": {"r_max_m": 300},
            "kind": "difference",
            "tol": 0.1,
            "unit": "ns",
        },
        {
            "metric": "t_rms_ratio",
            "select": {"r_max_m": 300},
            "kind": "ratio",
            "tol": 0.05,
            "unit": "1",
        },
        {"metric": "xmax_diff_gcm2", "kind": "difference", "tol": 5.0, "unit": "g/cm2"},
    ]


def proton_gates() -> list[dict]:
    return [
        {
            "metric": "density_ratio",
            "select": {"r_min_m": 0},
            "kind": "ratio",
            "tol": 0.10,
            "unit": "1",
        },
        {
            "metric": "t_mean_diff_ns",
            "select": {"r_min_m": 0},
            "kind": "difference",
            "tol": 0.5,
            "unit": "ns",
        },
    ]


def muon_gates() -> list[dict]:
    # "light per impact bin +-2 %": radial bins around the undeflected core stand in for impact bins until
    # impact-centred bins and the ring radius are implemented (plan open item).
    return [
        {
            "metric": "density_ratio",
            "select": {"r_min_m": 0},
            "kind": "ratio",
            "tol": 0.02,
            "unit": "1",
        }
    ]


def shower_case(
    cid,
    name,
    stage,
    desc,
    *,
    primary,
    energy,
    zenith=20,
    azimuth=0,
    start,
    showers,
    block,
    tel=LEGACY_TEL,
    inputs=None,
    gates=None,
    edges=None,
    ref="c7",
    test="c8",
    record=None,
    overrides=None,
    requires=None,
    extra_commands=None,
):
    if edges is None:
        edges = plane_edges(tel, zenith, azimuth)
    if gates == "gamma":
        gates = gamma_gates(edges)
    case = {
        "id": cid,
        "name": name,
        "stage": stage,
        "kind": "shower",
        "description": desc,
        "requires": requires or [],
        "inputs": inputs or {"mode": "legacy"},
        "primary": primary,
        "energy_gev": energy,
        "zenith_deg": zenith,
        "azimuth_deg": azimuth,
        "start": start,
        "showers": showers,
        "block_size": block,
        "telescopes": tel,
        "reuse": {"n": 1, "radius_m": 0},
        "overrides": overrides or {},
        "analysis": {"radial_edges_m": edges, "azimuth_bins": 1},
        "commands": (extra_commands or []) + merge_compare(ref, test),
        "gates": count_gates(showers) + (gates or []),
    }
    if record:
        case["record"] = record
    return case


FIXED = {"mode": "fixed_height", "height_m": 25000}
RECORD_ALL = [
    {"metric": "density_ratio"},
    {"metric": "t_mean_diff_ns"},
    {"metric": "light_ratio"},
    {"metric": "xmax_diff_gcm2"},
]


def muon_start(energy):
    # FIXCHI 135.794 g/cm2 <-> 15001.15 m (level2-results.md); anchor to be confirmed with the new dump
    return {"mode": "fixed_depth", "depth_gcm2": 135.794, "height_m": 15001.15}


def reference_cases() -> list[dict]:
    out = []
    smoke = shower_case(
        "reference.smoke-g100-z20",
        "Smoke test: 5 gamma showers, 100 GeV, 20 deg, legacy inputs",
        1,
        "Five showers per code exercise cards, containers, readers, merging and reporting. Only shower counts are "
        "gated; physics values are recorded.",
        primary="gamma",
        energy=100,
        start=FIXED,
        showers=5,
        block=5,
        record=RECORD_ALL,
    )
    out.append(("reference/smoke-g100-z20.json", smoke))
    legacy = shower_case(
        "reference.legacy-g100-z20",
        "Legacy regression: gamma 100 GeV, 20 deg, fixed 25 km start, 1000 showers",
        1,
        "Reproduces the level-2 g100_z20_n1000 comparison (atmprof1, 25 km first interaction, 50 uT along +x). "
        "Expected from level2-results.md: density ratio 1.02-1.06 per telescope and mean dt about -0.15 +- 0.03 ns, "
        "so the gamma gates are expected to fail or be inconclusive until the cascade difference is resolved. "
        "Inputs reserved for regression.",
        primary="gamma",
        energy=100,
        start=FIXED,
        showers=1000,
        block=50,
        gates="gamma",
        record=RECORD_ALL,
    )
    out.append(("reference/legacy-g100-z20.json", legacy))
    for energy, n, block in ((100, 1000, 100), (1000, 200, 20)):
        tag = "g100" if energy == 100 else "g1000"
        case = shower_case(
            f"reference.c7build-{tag}-z20",
            f"C7 7.8050 optimised (AVX2) against generic build, gamma {energy} GeV, 20 deg",
            1,
            "Decides whether the optimised production build may replace the generic build for the grid. "
            "Both builds run with the same seeds, so they are compared shower by shower (paired). "
            "Assumption (plan gives no tolerance): largest per-telescope density difference 1 %, largest "
            "mean-time difference 0.05 ns. Reference code c7-generic, test code c7 (AVX2). Unpaired "
            "ratios are recorded only.",
            primary="gamma",
            energy=energy,
            start=FIXED,
            showers=n,
            block=block,
            ref="c7-generic",
            test="c7",
            gates=[
                {
                    "metric": "paired_density_rel_diff_max",
                    "kind": "difference",
                    "tol": 0.01,
                    "unit": "1",
                },
                {
                    "metric": "paired_t_mean_absdiff_max_ns",
                    "kind": "difference",
                    "tol": 0.05,
                    "unit": "ns",
                },
            ],
            record=RECORD_ALL,
        )
        out.append((f"reference/c7build-{tag}-z20.json", case))
    return out


REPLAY_GATES = [
    {
        "metric": "substep_count_mismatches",
        "kind": "exact",
        "expected": 0,
        "tol": 0,
        "unit": "segments",
    },
    {
        "metric": "bunch_count_mismatches",
        "kind": "exact",
        "expected": 0,
        "tol": 0,
        "unit": "segments",
    },
    # plan: relative total yield difference <= 1 %; the per-segment maximum is recorded only
    {"metric": "yield_rel_diff_total", "kind": "difference", "tol": 0.01, "unit": "1"},
    {"metric": "cos_cone_absdiff_max", "kind": "difference", "tol": 1e-6, "unit": "1"},
    {"metric": "time_absdiff_max_ns", "kind": "difference", "tol": 1e-6, "unit": "ns"},
    # largest per-case limit of the C8 replay test (LOOPFL 1: 2e-6)
    {
        "metric": "sin2_absdiff_max_near_threshold",
        "kind": "difference",
        "tol": 2e-6,
        "unit": "1",
    },
]


def replay_cases() -> list[dict]:
    out = []
    for sample in ("gamma100", "proton1000"):
        fixture = f"c7dump-{sample}"
        out.append(
            (
                f"replay/reference-vs-c7dump-{sample}.json",
                {
                    "id": f"replay.reference-vs-c7dump-{sample}",
                    "name": f"Python CERENK reference against the recorded C7 emission ({sample} dump)",
                    "stage": 2,
                    "kind": "replay",
                    "description": "Validates the independent Python reference of CERENK on real C7 tracks before it is "
                    "used on synthetic tracks. Same segments, emission compared by segment and sub-step.",
                    "requires": [fixture],
                    "segments": fixture,
                    "emitters": ["c7-dump", "reference"],
                    "commands": [
                        {
                            "name": "convert",
                            "argv": C8VAL
                            + [
                                "segments",
                                "convert-c7",
                                f"${{C8VAL_FIXTURES}}/c7dump/{sample}.cerdump.txt",
                                "--out",
                                "{out}/segments",
                            ],
                        },
                        {
                            "name": "reference",
                            "argv": C8VAL
                            + [
                                "segments",
                                "reference",
                                "{out}/segments/segments.csv",
                                "--out",
                                "{out}/emission-reference.csv",
                            ],
                        },
                        {
                            "name": "compare",
                            "argv": C8VAL
                            + [
                                "segments",
                                "compare",
                                "{out}/segments/emission-c7.csv",
                                "{out}/emission-reference.csv",
                                "--out",
                                "{out}/metrics.json",
                            ],
                        },
                    ],
                    "gates": REPLAY_GATES,
                },
            )
        )
        out.append(
            (
                f"replay/c8-vs-c7dump-{sample}.json",
                {
                    "id": f"replay.c8-vs-c7dump-{sample}",
                    "name": f"C8 emission against the recorded C7 emission on identical tracks ({sample} dump)",
                    "stage": 2,
                    "kind": "replay",
                    "description": "C8 segment replay driver (corsika8-gm testCherenkovSegmentReplay) on the converted "
                    "segment table, compared with the C7 B lines.",
                    "requires": [fixture, "c8-dev", "c8-segment-replay"],
                    "segments": fixture,
                    "emitters": ["c7-dump", "c8"],
                    "commands": [
                        {
                            "name": "convert",
                            "argv": C8VAL
                            + [
                                "segments",
                                "convert-c7",
                                f"${{C8VAL_FIXTURES}}/c7dump/{sample}.cerdump.txt",
                                "--out",
                                "{out}/segments",
                            ],
                        },
                        {
                            "name": "compare",
                            "argv": C8VAL
                            + [
                                "segments",
                                "compare",
                                "{out}/segments/emission-c7.csv",
                                f"${{C8VAL_FIXTURES}}/c8replay/{sample}-emission-c8.csv",
                                "--out",
                                "{out}/metrics.json",
                            ],
                        },
                    ],
                    "gates": REPLAY_GATES,
                },
            )
        )
    out.append(
        (
            "replay/c8-vs-reference-synthetic.json",
            {
                "id": "replay.c8-vs-reference-synthetic",
                "name": "C8 emission against the Python CERENK reference on synthetic segments",
                "stage": 2,
                "kind": "replay",
                "description": "e+-, mu+-, protons, threshold crossings and long bending steps from fixtures/segments.",
                "requires": ["c8-dev", "c8-segment-replay"],
                "segments": "fixtures/segments/synthetic.csv",
                "emitters": ["reference", "c8"],
                "commands": [
                    {
                        "name": "reference",
                        "argv": C8VAL
                        + [
                            "segments",
                            "reference",
                            "{repo}/fixtures/segments/synthetic.csv",
                            "--out",
                            "{out}/emission-reference.csv",
                        ],
                    },
                    {
                        "name": "compare",
                        "argv": C8VAL
                        + [
                            "segments",
                            "compare",
                            "{out}/emission-reference.csv",
                            "${C8VAL_FIXTURES}/c8replay/synthetic-emission-c8.csv",
                            "--out",
                            "{out}/metrics.json",
                        ],
                    },
                ],
                "gates": REPLAY_GATES,
            },
        )
    )
    return out


def shower_grid() -> list[dict]:
    out = []
    samples = [
        ("gamma", 100, 1000, 50, "gamma", LEGACY_TEL, None),
        ("electron", 100, 1000, 50, "gamma", LEGACY_TEL, None),
        ("mu-", 8, 200, 50, muon_gates(), MUON_TEL, None),
        ("mu-", 20, 200, 50, muon_gates(), MUON_TEL, None),
        ("mu-", 100, 200, 50, muon_gates(), MUON_TEL, None),
        ("proton", 1000, 200, 20, proton_gates(), LEGACY_TEL, None),
        ("proton", 10000, 50, 5, proton_gates(), LEGACY_TEL, None),
    ]
    for primary, energy, n, block, gates, tel, edges in samples:
        tag = f"{PRIMARY_NAME[primary]}{energy}"
        start = muon_start(energy) if primary.startswith("mu") else FIXED
        # legacy inputs (diagnosis, runnable now); gamma 100 GeV is reference.legacy-g100-z20
        if tag != "g100":
            out.append(
                (
                    f"shower/legacy-z20-{tag}.json",
                    shower_case(
                        f"shower.legacy-z20-{tag}",
                        f"{primary} {energy} GeV, 20 deg, legacy inputs, fixed start",
                        3,
                        "Diagnostic comparison with legacy inputs (atmprof1, 2156 m, 50 uT along +x, IACT impact correction "
                        "off). Protons: EPOS-LHC-R + UrQMD, transition 79.4328 GeV in both codes.",
                        primary=primary,
                        energy=energy,
                        start=start,
                        showers=n,
                        block=block,
                        tel=tel,
                        edges=edges,
                        gates=gates,
                        record=RECORD_ALL,
                    ),
                )
            )
        # CTAO North inputs (blocked until C8 accepts the site field and rotation)
        out.append(
            (
                f"shower/north-z20-{tag}-fixed.json",
                shower_case(
                    f"shower.north-z20-{tag}-fixed",
                    f"{primary} {energy} GeV, 20 deg, CTAO North inputs, fixed start",
                    3,
                    "Site inputs resolved from simulation-models (model 8.0.0) via c8val inputs; BLOCKED while items are "
                    "unmatched (C8 field, ARRANG).",
                    primary=primary,
                    energy=energy,
                    start=start,
                    showers=n,
                    block=block,
                    tel=tel,
                    edges=edges,
                    gates=gates,
                    inputs={"mode": "site", "site": "North", "model_version": "8.0.0"},
                    extra_commands=[
                        {
                            "name": "inputs",
                            "argv": C8VAL
                            + [
                                "inputs",
                                "--site",
                                "North",
                                "--model-version",
                                "8.0.0",
                                "--out",
                                "{out}/resolved-inputs.json",
                            ],
                        }
                    ],
                ),
            )
        )
    # grid expansion with legacy inputs: zenith and opposite azimuth (gamma 100 GeV)
    for zen, az in ((40, 0), (60, 0), (20, 180)):
        out.append(
            (
                f"shower/legacy-z{zen}-az{az}-g100.json",
                shower_case(
                    f"shower.legacy-z{zen}-az{az}-g100",
                    f"gamma 100 GeV, {zen} deg, azimuth {az} deg, legacy inputs",
                    3,
                    "Grid expansion in zenith and azimuth (offset signs, time origin).",
                    primary="gamma",
                    energy=100,
                    zenith=zen,
                    azimuth=az,
                    start=FIXED,
                    showers=1000,
                    block=50,
                    gates="gamma",
                    record=RECORD_ALL,
                ),
            )
        )
    out.append(
        (
            "shower/south-z20-g100-fixed.json",
            shower_case(
                "shower.south-z20-g100-fixed",
                "gamma 100 GeV, 20 deg, CTAO South inputs, fixed start",
                3,
                "South field signs and sphere heights; BLOCKED while C8 cannot take the site field.",
                primary="gamma",
                energy=100,
                start=FIXED,
                showers=1000,
                block=50,
                gates="gamma",
                inputs={"mode": "site", "site": "South", "model_version": "8.0.0"},
                extra_commands=[
                    {
                        "name": "inputs",
                        "argv": C8VAL
                        + [
                            "inputs",
                            "--site",
                            "South",
                            "--model-version",
                            "8.0.0",
                            "--out",
                            "{out}/resolved-inputs.json",
                        ],
                    }
                ],
            ),
        )
    )
    return out


def response_cases() -> list[dict]:
    out = []
    for sample in ("legacy-z20-g100", "legacy-z20-p1000", "legacy-z20-mu20"):
        out.append(
            (
                f"response/{sample}.json",
                {
                    "id": f"response.{sample}",
                    "name": f"Telescope response with obdeect: {sample}",
                    "stage": 4,
                    "kind": "response",
                    "description": "C7 (stream from-corsika) and C8 (stream from-corsika8) photons through identical obdeect "
                    "optics and camera models, same wavelength sampling. Hillas size, width and length within "
                    "2 %, trigger rate within 5 %. The response pipeline (c8val response) is not implemented yet.",
                    "requires": ["obdeect-from-corsika8", "c8val-response"],
                    "samples": [f"shower.{sample}"],
                    "obdeect": {"telescope": "LSTN-01", "model_version": "8.0.0"},
                    "commands": [],
                    "gates": [
                        {"metric": m, "kind": "ratio", "tol": 0.02, "unit": "1"}
                        for m in (
                            "hillas_size_ratio",
                            "hillas_width_ratio",
                            "hillas_length_ratio",
                        )
                    ]
                    + [
                        {
                            "metric": "trigger_rate_ratio",
                            "kind": "ratio",
                            "tol": 0.05,
                            "unit": "1",
                        }
                    ],
                },
            )
        )
    return out


def main() -> None:
    written = {}
    for rel, case in (
        reference_cases() + replay_cases() + shower_grid() + response_cases()
    ):
        if case["kind"] == "replay":
            case["record"] = [{"metric": "yield_rel_diff_max"}]
        path = REPO / "cases" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(case, indent=2) + "\n")
        written.setdefault(rel.split("/")[0], []).append(f"../cases/{rel}")
    suites = {
        "smoke": ["../cases/reference/smoke-g100-z20.json"],
        "reference": written["reference"],
        "replay": written["replay"],
        "shower-legacy": [c for c in written["shower"] if "/legacy-" in c],
        "shower-site": [c for c in written["shower"] if "/legacy-" not in c],
        "response": written["response"],
    }
    suites["full"] = sorted({c for k, v in suites.items() if k != "smoke" for c in v})
    for sid, cases in suites.items():
        (REPO / "suites" / f"{sid}.json").write_text(
            json.dumps({"id": sid, "cases": cases}, indent=2) + "\n"
        )
    print(f"{sum(len(v) for v in written.values())} cases, {len(suites)} suites")


if __name__ == "__main__":
    main()
