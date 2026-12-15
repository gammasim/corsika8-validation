"""Experiment 4: 1 TeV proton (20 deg): longitudinal muon/hadron/e+- content and C8 ground-particle content."""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from corsika8_validation import profiles
from corsika8_validation.gates import bootstrap_interval

RAW = Path(
    "/lustre/fs24/group/cta/users/maierg/corsika8/raw/c8-347765a9/shower.legacy-z20-p1000"
)
OUT = Path("/lustre/fs24/group/cta/users/maierg/corsika8/results/showers/exp4")
OUT.mkdir(parents=True, exist_ok=True)
ATM = RAW / "c7/block-000/atmprof1.dat"
T1 = profiles.atmosphere_thickness_gcm2(
    ATM, 25000.0 if False else 2500000.0 * 0 + 25000.0
)
COS = math.cos(math.radians(20.0))
NB = 10
BLOCKS = [
    b for b in range(10) if b != 4
]  # block 4: C8 run failed (UrQMD exit), skipped for both codes
GRID = np.arange(0.0, 1001.0, 10.0)


def long_c7(b):
    lines = (RAW / f"c7/block-{b:03d}/DAT000001.long").read_text().splitlines()
    out = []
    for k, line in enumerate(lines):
        if "LONGITUDINAL DISTRIBUTION IN" in line and "ENERGY" not in line:
            rows = []
            for r in lines[k + 2 :]:
                p = r.split()
                if len(p) < 10 or not p[0][0].isdigit():
                    break
                rows.append([float(x) for x in p[:10]])
            out.append(np.array(rows))
    return out


def species_c7():
    res = {k: [] for k in ("charged", "muon", "hadron", "epm", "xlast")}
    last = []
    for b in BLOCKS:
        for a in long_c7(b):
            d = (a[:, 0] - T1) / COS
            last.append(a[-1, 0])
            res["charged"].append(np.interp(GRID, d, a[:, 7], left=0, right=0))
            res["muon"].append(np.interp(GRID, d, a[:, 4] + a[:, 5], left=0, right=0))
            res["hadron"].append(np.interp(GRID, d, a[:, 6], left=0, right=0))
            res["epm"].append(np.interp(GRID, d, a[:, 2] + a[:, 3], left=0, right=0))
    res = {k: np.array(v) for k, v in res.items() if k != "xlast"}
    return res, np.array(last)


def species_c8():
    res = {k: [] for k in ("charged", "muon", "hadron", "epm")}
    for b in BLOCKS:
        t = pq.read_table(
            str(RAW / f"c8/block-{b:03d}/out/profile/profile.parquet")
        ).to_pydict()
        sh = np.asarray(t["shower"])
        X = np.asarray(t["X"], float)
        for s in np.unique(sh):
            m = sh == s
            o = np.argsort(X[m])
            d = X[m][o]
            g = lambda name, t=t, m=m, o=o: np.asarray(t[name], float)[m][o]
            res["charged"].append(np.interp(GRID, d, g("charged"), left=0, right=0))
            res["muon"].append(
                np.interp(GRID, d, g("muplus") + g("muminus"), left=0, right=0)
            )
            res["hadron"].append(np.interp(GRID, d, g("hadron"), left=0, right=0))
            res["epm"].append(
                np.interp(GRID, d, g("electron") + g("positron"), left=0, right=0)
            )
    return {k: np.array(v) for k, v in res.items()}


def ground_c8():
    """C8 observation-plane particles: muons, hadrons, e+- per shower within r bins (per shower mean)."""
    rows = {"shower": [], "pdg": [], "r": [], "w": [], "E": []}
    for b in BLOCKS:
        t = pq.read_table(
            str(RAW / f"c8/block-{b:03d}/out/particles/particles.parquet")
        ).to_pydict()
        sh = np.asarray(t["shower"]) + 1000 * b
        rows["shower"].append(sh)
        rows["pdg"].append(np.asarray(t["pdg"]))
        rows["r"].append(np.hypot(np.asarray(t["x"], float), np.asarray(t["y"], float)))
        rows["w"].append(np.asarray(t["weight"], float))
        rows["E"].append(np.asarray(t["kinetic_energy"], float))
    return {k: np.concatenate(v) for k, v in rows.items()}


def main():
    p7, last7 = species_c7()
    p8 = species_c8()
    res = {"n_c7": len(p7["charged"]), "n_c8": len(p8["charged"])}
    rng = np.random.default_rng(1)
    idx7 = rng.integers(0, res["n_c7"], (2000, res["n_c7"]))
    idx8 = rng.integers(0, res["n_c8"], (2000, res["n_c8"]))
    bins = {}
    for k in ("charged", "muon", "hadron", "epm"):
        rb = []
        for lo in range(0, 1000, 100):
            sl = slice(lo // 10, lo // 10 + 10)
            a = p7[k][:, sl].mean(axis=1)
            bb = p8[k][:, sl].mean(axis=1)
            ma = a[idx7].mean(axis=1)
            mb = bb[idx8].mean(axis=1)
            with np.errstate(all="ignore"):
                r = mb / ma
            rb.append(
                [
                    lo,
                    float(bb.mean()),
                    float(a.mean()),
                    float(np.nanpercentile(r, 2.5)),
                    float(np.nanpercentile(r, 97.5)),
                ]
            )
        bins[k] = rb
    res["depth_bins_100gcm2"] = bins
    res["profile_mean_at_depth"] = {
        k: {
            "c7": float(p7[k].mean(axis=0)[GRID.searchsorted(d)]),
            "c8": float(p8[k].mean(axis=0)[GRID.searchsorted(d)]),
        }
        for k in ("muon", "hadron")
        for d in (300.0, 600.0, 900.0)
    }
    res["c7_last_long_depth_mean"] = float(last7.mean()) if last7.size else None
    res["c7_last_long_depth_min_max"] = (
        [float(last7.min()), float(last7.max())] if last7.size else None
    )
    g8 = ground_c8()
    nsh = res["n_c8"]

    def per_shower(mask):
        return float(np.sum(g8["w"][mask]) / nsh)

    rr = g8["r"]
    mu = np.isin(g8["pdg"], [13, -13])
    had = np.isin(g8["pdg"], [2112, 2212, -2112, -2212, 211, -211, 321, -321, 130, 310])
    res["c8_ground"] = {
        "muon_per_shower_all": per_shower(mu),
        "muon_per_shower_r<50": per_shower(mu & (rr < 50)),
        "muon_per_shower_50<r<150": per_shower(mu & (rr >= 50) & (rr < 150)),
        "muon_per_shower_r>150": per_shower(mu & (rr >= 150)),
        "hadron_per_shower_all": per_shower(had),
        "hadron_per_shower_r<50": per_shower(had & (rr < 50)),
        "particles_total": len(rr),
        "showers": nsh,
    }
    # C8 xmax/nmax (proton) from showers.parquet
    xs7, xs8 = [], []
    for b in BLOCKS:
        xs7 += (
            pq.read_table(
                str(RAW / f"c7/block-{b:03d}/showers.parquet"), columns=["xmax_gcm2"]
            )
            .column(0)
            .to_pylist()
        )
        xs8 += (
            pq.read_table(
                str(RAW / f"c8/block-{b:03d}/showers.parquet"), columns=["xmax_gcm2"]
            )
            .column(0)
            .to_pylist()
        )
    x7 = np.asarray(xs7, float)
    x8 = np.asarray(xs8, float)
    lo, hi = bootstrap_interval(
        lambda a, b: float(np.nanmean(b) - np.nanmean(a)), x7, x8, n_boot=2000, seed=1
    )
    res["xmax"] = {
        "c7": float(np.nanmean(x7)),
        "c8": float(np.nanmean(x8)),
        "diff": float(np.nanmean(x8) - np.nanmean(x7)),
        "ci": [lo, hi],
        "n": [len(x7), len(x8)],
    }
    with open(OUT / "exp4.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "depth_bins_100gcm2"},
            indent=1,
            default=float,
        )
    )
    for k, rb in bins.items():
        print(k)
        for row in rb:
            print("  ", row)


if __name__ == "__main__":
    main()
