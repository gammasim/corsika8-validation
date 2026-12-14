"""Experiment 3: emission heights, emission depth and longitudinal profiles, legacy gamma 100 GeV 20 deg."""

import itertools
import json
import math
from pathlib import Path

import numpy as np

from corsika8_validation import profiles
from corsika8_validation.gates import bootstrap_interval
from corsika8_validation.readers import C7Run, C8Run
from corsika8_validation.summary import _case_telescopes

RAW = Path(
    "/lustre/fs24/group/cta/users/maierg/corsika8/raw/c8-347765a9/reference.legacy-g100-z20"
)
with open(
    "/cephfs/users/maierg/CTA/simpipe/202612/corsika8-cherenkov/validation-wt/showers/cases/reference/legacy-g100-z20.json"
) as fh:
    CASE = json.load(fh)
OUT = Path("/lustre/fs24/group/cta/users/maierg/corsika8/results/showers/exp3")
OUT.mkdir(parents=True, exist_ok=True)
ATM = RAW / "c7/block-000/atmprof1.dat"
H0 = 25000.0
COS = math.cos(math.radians(20.0))
hgrid = np.arange(0.0, 60000.0 + 1, 100.0)
Xv = np.array([profiles.atmosphere_thickness_gcm2(ATM, h) for h in hgrid])
T1 = profiles.atmosphere_thickness_gcm2(ATM, H0)


def depth_of_height(h):
    return (np.interp(h, hgrid, Xv) - T1) / COS


BLOCKS = range(20)
BS = 50
_, _, zs, _ = _case_telescopes(CASE)


def gather(code):
    rows = {"r": [], "zem": [], "w": [], "shower": []}
    for b in BLOCKS:
        if code == "c7":
            run = C7Run(next((RAW / f"c7/block-{b:03d}").glob("*.iact")))
            tels = run.telescopes
            it = run.iter_showers()
        else:
            run = C8Run(RAW / f"c8/block-{b:03d}/out/cherenkov", zs)
            tels = run.telescopes
            it = run.iter_showers(n_showers=BS)
        for sh in it:
            for reuse in sh.reuses:
                for ti, bn in reuse.bunches.items():
                    t = tels[ti]
                    r = math.hypot(t.x_m + reuse.offset_x_m, t.y_m + reuse.offset_y_m)
                    n = len(bn)
                    rows["r"].append(np.full(n, r))
                    rows["zem"].append(bn.zem_m)
                    rows["w"].append(bn.photons)
                    rows["shower"].append(np.full(n, b * BS + sh.shower_index))
    return {k: np.concatenate(v) for k, v in rows.items()}


def emission_tables(code, g):
    d = depth_of_height(g["zem"])
    edges_r = [0, 50, 100, 150, 200, 250, 300, 400, 500, 1000]
    tab = []
    for lo, hi in itertools.pairwise(edges_r):
        m = (g["r"] >= lo) & (g["r"] < hi) & (g["w"] > 0)
        if not m.any():
            tab.append((lo, hi, float("nan"), float("nan"), 0.0))
            continue
        w = g["w"][m]
        tab.append(
            (
                lo,
                hi,
                float(np.sum(w * g["zem"][m]) / w.sum()),
                float(np.sum(w * d[m]) / w.sum()),
                float(w.sum()),
            )
        )
    dbins = np.arange(0, 1001, 20.0)
    m = g["w"] > 0
    hist, _ = np.histogram(d[m], bins=dbins, weights=g["w"][m])
    return tab, hist / hist.sum(), dbins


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


GRID = np.arange(0.0, 1001.0, 10.0)


def profiles_c7():
    res = {k: [] for k in ("charged", "epm", "photon", "muon", "cher")}
    for b in BLOCKS:
        for a in long_c7(b):
            d = (a[:, 0] - T1) / COS
            res["charged"].append(np.interp(GRID, d, a[:, 7], left=0, right=0))
            res["epm"].append(np.interp(GRID, d, a[:, 2] + a[:, 3], left=0, right=0))
            res["photon"].append(np.interp(GRID, d, a[:, 1], left=0, right=0))
            res["muon"].append(np.interp(GRID, d, a[:, 4] + a[:, 5], left=0, right=0))
            res["cher"].append(np.interp(GRID, d, a[:, 9], left=0, right=0))
    return {k: np.array(v) for k, v in res.items()}


def profiles_c8():
    import pyarrow.parquet as pq

    res = {k: [] for k in ("charged", "epm", "photon", "muon", "cher")}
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
            res["epm"].append(
                np.interp(GRID, d, g("electron") + g("positron"), left=0, right=0)
            )
            res["photon"].append(np.interp(GRID, d, g("photon"), left=0, right=0))
            res["muon"].append(
                np.interp(GRID, d, g("muplus") + g("muminus"), left=0, right=0)
            )
            res["cher"].append(np.zeros_like(GRID))
    return {k: np.array(v) for k, v in res.items()}


def xmax_nmax(code):
    import pyarrow.parquet as pq

    xs, ns = [], []
    for b in BLOCKS:
        t = pq.read_table(
            str(RAW / f"{code}/block-{b:03d}/showers.parquet"),
            columns=["xmax_gcm2", "nmax"],
        ).to_pydict()
        xs += t["xmax_gcm2"]
        ns += t["nmax"]
    return np.asarray(xs, float), np.asarray(ns, float)


def main():
    result = {}
    gs = {c: gather(c) for c in ("c7", "c8")}
    for c in gs:
        print(
            c,
            "photon bunches",
            len(gs[c]["w"]),
            "photons",
            gs[c]["w"].sum(),
            flush=True,
        )
    emis = {}
    for c, value in gs.items():
        tab, hist, dbins = emission_tables(c, value)
        emis[c] = (tab, hist)
    result["emission_height_by_r"] = {c: emis[c][0] for c in emis}
    result["emission_depth_hist_20gcm2"] = {
        "bins_lo": dbins[:-1].tolist(),
        "c7": emis["c7"][1].tolist(),
        "c8": emis["c8"][1].tolist(),
    }
    # Xmax and Nmax per shower
    x7, n7 = xmax_nmax("c7")
    x8, n8 = xmax_nmax("c8")
    result["xmax"] = {
        "c7_mean": float(np.nanmean(x7)),
        "c8_mean": float(np.nanmean(x8)),
        "c7_n": len(x7),
        "c8_n": len(x8),
    }
    result["xmax"]["diff_c8_minus_c7"], result["xmax"]["ci"] = None, None
    lo, hi = bootstrap_interval(
        lambda a, b: float(np.nanmean(b) - np.nanmean(a)), x7, x8, n_boot=2000, seed=1
    )
    result["xmax"]["diff_c8_minus_c7"] = float(np.nanmean(x8) - np.nanmean(x7))
    result["xmax"]["ci"] = [lo, hi]
    lo, hi = bootstrap_interval(
        lambda a, b: float(np.nanmean(b) / np.nanmean(a)), n7, n8, n_boot=2000, seed=1
    )
    result["nmax"] = {
        "c7_mean": float(np.mean(n7)),
        "c8_mean": float(np.mean(n8)),
        "ratio": float(np.mean(n8) / np.mean(n7)),
        "ci": [lo, hi],
    }
    # longitudinal profiles on a 10 g/cm2 slant grid, 20 g/cm2 bins
    p7 = profiles_c7()
    p8 = profiles_c8()
    prof = {}
    rng = np.random.default_rng(1)
    idx7 = rng.integers(0, len(p7["charged"]), (2000, len(p7["charged"])))
    idx8 = rng.integers(0, len(p8["charged"]), (2000, len(p8["charged"])))
    for k in ("charged", "epm", "photon", "muon", "cher"):
        if k == "cher" and p8[k].max() == 0:
            continue
        # bootstrap of bin-averaged ratio
        rb = []
        for lo_g in range(0, 1000, 20):
            sl = slice(lo_g // 10, lo_g // 10 + 2)
            a = p7[k][:, sl].mean(axis=1)
            bb = p8[k][:, sl].mean(axis=1)
            ma = a[idx7].mean(axis=1)
            mb = bb[idx8].mean(axis=1)
            r = mb / ma
            rb.append(
                [
                    float(np.nanmean(bb) / np.nanmean(a)),
                    float(np.nanpercentile(r, 2.5)),
                    float(np.nanpercentile(r, 97.5)),
                ]
            )
        prof[k] = rb
    result["profile_ratio_20gcm2"] = {
        "depth_lo": list(range(0, 1000, 20)),
        "bins": prof,
    }
    # total number of profile units per code at the maximum
    result["profile_max"] = {
        k: {
            "c7": float(p7[k].mean(axis=0).max()),
            "c8": float(p8[k].mean(axis=0).max()),
            "c7_depth": float(GRID[p7[k].mean(axis=0).argmax()]),
            "c8_depth": float(GRID[p8[k].mean(axis=0).argmax()]),
        }
        for k in ("charged", "epm", "photon", "muon")
    }
    with open(OUT / "exp3.json", "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    print(
        json.dumps(
            {k: result[k] for k in ("xmax", "nmax", "profile_max")},
            indent=1,
            default=float,
        )
    )
    for row in result["emission_height_by_r"]["c7"]:
        print("c7", row)
    for row in result["emission_height_by_r"]["c8"]:
        print("c8", row)


if __name__ == "__main__":
    main()
