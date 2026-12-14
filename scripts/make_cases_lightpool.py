"""Write the light-pool cases (cases/lightpool/*.json) and suites/lightpool.json.

Usage: python scripts/make_cases_lightpool.py

30 cases: gamma 100 GeV, fixed 25 km start, legacy inputs (atmprof1, 2156 m), zenith 20, 40, 60
deg, layout grid (31 x 31 spheres, 20 m spacing) or ring (80 spheres on 350..1000 m), and field:
b0 (1 nT along +x, C7 rejects MAGNET 0 0: "MAGNETIC FIELD MUST NOT BE ZERO", corsika.F:3159),
north, north reversed, south, south reversed (site field and ARRANG from simulation-models 8.0.0).
Showers: 200 per code, block 20. Gates per validation-plan.md section 3 where the layout has
spheres in the gated range: the ring layout has none inside 300 m, so its gates are ground
density beyond 300 m only; the rest is recorded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from corsika8_validation.lightpool import (
    grid_layout,
    ring_layout,
)

PY = "{python}"
C8VAL = [PY, "-m", "corsika8_validation"]
ZENITHS = (20, 40, 60)
SHOWERS = 200
BLOCK = 20

# field name -> (magnetic_field_ut, arrang_deg)
FIELDS = {
    "b0": ([0.001, 0.0], 0.0),
    "north": ([30.909, 23.409], -4.3167),
    "north-rev": ([-30.909, -23.409], -4.3167),
    "south": ([20.552, -9.367], -4.533),
    "south-rev": ([-20.552, 9.367], -4.533),
}

# plane-distance bins (shower-plane radial) and ground bins per layout
LAYOUTS = {
    "grid": {
        "tel": grid_layout,
        "plane_edges": [0, 50, 100, 150, 200, 250, 300, 350, 400, 450],
        "ground_edges": [0, 50, 100, 150, 200, 250, 300, 350, 400, 450],
        "az_r_ranges": [[100, 200], [200, 300]],
        "ellipticity_r_max": 300,
        "description": "31 x 31 Cartesian grid of 5 m spheres at 20 m spacing (961 spheres)",
    },
    "ring": {
        "tel": ring_layout,
        "plane_edges": [0, 250, 350, 450, 550, 650, 750, 850, 950, 1050],
        "ground_edges": [0, 300, 375, 425, 475, 525, 575, 650, 750, 850, 950, 1050],
        "az_r_ranges": [[350, 500], [800, 1000]],
        "ellipticity_r_max": 1050,
        "description": "rings of 5 m spheres at 350..1000 m, 8 azimuths each (80 spheres)",
    },
}


def gates_for(layout: str) -> list[dict]:
    def g(metric, kind, tol, unit, select=None):
        d = {"metric": metric, "kind": kind, "tol": tol, "unit": unit}
        if select:
            d["select"] = select
        return d

    if layout == "grid":
        return [
            g("lp_density_ratio", "ratio", 0.05, "1", {"r_max_m": 300}),
            g("lp_density_ratio", "ratio", 0.10, "1", {"r_min_m": 300}),
            g("lp_density_ratio_ground", "ratio", 0.05, "1", {"r_max_m": 300}),
            g("lp_density_ratio_ground", "ratio", 0.10, "1", {"r_min_m": 300}),
            g("lp_t_mean_diff_ns", "difference", 0.1, "ns", {"r_max_m": 300}),
            g("lp_t_rms_ratio", "ratio", 0.05, "1", {"r_max_m": 300}),
            g("lp_angle_mean_diff_deg", "difference", 0.01, "deg", {"r_max_m": 300}),
            g("lp_angle_width68_ratio", "ratio", 0.05, "1", {"r_max_m": 300}),
        ]
    # ring: no sphere inside ~300 m, so only the tail density gate applies
    return [
        g("lp_density_ratio_ground", "ratio", 0.10, "1", {"r_min_m": 300}),
        g("lp_density_ratio", "ratio", 0.10, "1", {"r_min_m": 300}),
    ]


RECORD = [
    {"metric": "lp_ellipticity_diff"},
    {"metric": "lp_emission_height_diff_m"},
    {"metric": "lp_t_q10_diff_ns"},
    {"metric": "lp_t_q90_diff_ns"},
    {"metric": "lp_angle_point_mean_diff_deg"},
    {"metric": "lp_density_ratio_az"},
    {"metric": "lp_t_mean_diff_az_ns"},
    {"metric": "density_ratio"},
    {"metric": "t_mean_diff_ns"},
]


def build_case(layout: str, field: str, zen: int) -> dict:
    spec = LAYOUTS[layout]
    b, arrang = FIELDS[field]
    cid = f"lightpool.{layout}-{field}-z{zen}"
    tel = spec["tel"]()
    tel_block = {
        "x_m": tel["x_m"],
        "y_m": tel["y_m"],
        "z_m": tel["z_m"],
        "radius_m": tel["radius_m"],
    }
    count_gates = [
        {
            "metric": "showers_ref",
            "kind": "exact",
            "expected": SHOWERS,
            "tol": 0,
            "unit": "showers",
        },
        {
            "metric": "showers_test",
            "kind": "exact",
            "expected": SHOWERS,
            "tol": 0,
            "unit": "showers",
        },
    ]
    commands = [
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
                "c7",
                "c8",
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
                "c7",
                "--test-code",
                "c8",
                "--out",
                "{out}/metrics.json",
            ],
        },
        {
            "name": "lightpool-compare",
            "argv": C8VAL
            + [
                "lightpool",
                "compare",
                "--case",
                "{case}",
                "--lightpool",
                "{out}/merged/lightpool.parquet",
                "--out",
                "{out}/metrics.json",
                "--append",
            ],
        },
        {
            "name": "plot",
            "argv": C8VAL
            + [
                "plot",
                "--case",
                "{case}",
                "--metrics",
                "{out}/metrics.json",
                "--lightpool",
                "{out}/merged/lightpool.parquet",
                "--out",
                "{out}/plots",
            ],
        },
    ]
    return {
        "id": cid,
        "name": f"light pool {layout}, {field} field, gamma 100 GeV, {zen} deg",
        "stage": 3,
        "kind": "shower",
        "description": (
            f"Light-pool diagnostic: {spec['description']}; field {field} "
            f"(magnetic_field_ut {b}, arrang_deg {arrang}); legacy inputs and fixed 25 km start. "
            "Field 'b0' is 1 nT along +x instead of 0 because C7 rejects MAGNET 0 0. "
            "Gates on the 300 m bins follow validation-plan.md section 3 and apply only where the layout "
            "has spheres; everything else is recorded."
        ),
        "requires": [],
        "inputs": {"mode": "legacy"},
        "magnetic_field_ut": b,
        "arrang_deg": arrang,
        "primary": "gamma",
        "energy_gev": 100,
        "zenith_deg": zen,
        "azimuth_deg": 0,
        "start": {"mode": "fixed_height", "height_m": 25000},
        "showers": SHOWERS,
        "block_size": BLOCK,
        "telescopes": tel_block,
        "reuse": {"n": 1, "radius_m": 0},
        "overrides": {},
        "analysis": {
            "radial_edges_m": spec["plane_edges"],
            "azimuth_bins": 1,
            "lightpool": {
                "radial_edges_m": spec["plane_edges"],
                "ground_edges_m": spec["ground_edges"],
                "az_bins": 12,
                "az_r_ranges_m": spec["az_r_ranges"],
                "ellipticity_r_max_m": spec["ellipticity_r_max"],
                "hist_r_ranges_m": [[0, 100], [100, 300], [300, 600]],
            },
        },
        "commands": commands,
        "gates": count_gates + gates_for(layout),
        "record": RECORD,
    }


def main() -> int:
    out_dir = REPO / "cases" / "lightpool"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for layout in LAYOUTS:
        for field in FIELDS:
            for zen in ZENITHS:
                case = build_case(layout, field, zen)
                name = f"{layout}-{field}-z{zen}.json"
                (out_dir / name).write_text(json.dumps(case, indent=1) + "\n")
                names.append(name)
    suite = {"id": "lightpool", "cases": [f"../cases/lightpool/{n}" for n in names]}
    (REPO / "suites" / "lightpool.json").write_text(json.dumps(suite, indent=2) + "\n")
    print(f"wrote {len(names)} cases and suites/lightpool.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
