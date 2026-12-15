import math

import numpy as np

from corsika8_validation.gates import bootstrap_interval
from corsika8_validation.readers import C7Run, shower_direction
from corsika8_validation.summary import bunch_times_rel_ns
from corsika8_validation.tracks import read_light_csv

IACT = "/lustre/fs24/group/cta/users/maierg/corsika8/fixtures/c7dump/gamma100/gamma100.iact"
LIGHT = "/lustre/fs24/group/cta/users/maierg/corsika8/results/full-replay/gamma100/light-replay.csv"
run = C7Run(IACT)
shower = next(iter(run.iter_showers()))
d = shower_direction(20.0, 0.0)
tels = {t.index: t for t in run.telescopes}
c7 = {}
for reuse in shower.reuses[:1]:
    for ti, b in reuse.bunches.items():
        c7[ti] = {
            "w": np.asarray(b.photons, float),
            "t": bunch_times_rel_ns(b, d, 0.0),
            "n": len(b),
        }
c8 = read_light_csv(LIGHT)
for ti, dd in c8.items():
    t = tels[ti]
    px, py = t.x_m + dd["x"], t.y_m + dd["y"]
    dd["t"] = dd["t"] - (px * d[0] + py * d[1] + t.z_m * d[2]) / 0.299792458


def stats(w, t):
    m = np.sum(w * t) / np.sum(w)
    return math.sqrt(np.sum(w * (t - m) ** 2) / np.sum(w)), m


def rms_stat(a, b):
    return stats(a[:, 0], a[:, 1])[0]


out = {}
for ti in sorted(set(c7) & set(c8)):
    a = np.column_stack([c7[ti]["w"], c7[ti]["w"] * c7[ti]["t"]])
    b = np.column_stack([c8[ti]["w"], c8[ti]["w"] * c8[ti]["t"]])
    # rms needs per-bunch t: use bunch arrays directly
    wa, ta = c7[ti]["w"], c7[ti]["t"]
    wb, tb = c8[ti]["w"], c8[ti]["t"]
    r7, m7 = stats(wa, ta)
    r8, m8 = stats(wb, tb)
    A = np.column_stack([wa, ta])
    B = np.column_stack([wb, tb])

    def rs(x, y):
        return stats(x[:, 0], x[:, 1])[0]

    def rr(x, y):
        return rs(y, None) / rs(x, None)

    lo, hi = bootstrap_interval(
        lambda x, y: rs(y, None) / rs(x, None), A, B, n_boot=2000, seed=1
    )
    print(
        f"tel {ti}: C7 bunches {len(wa)} photons {wa.sum():.1f} t_rms {r7:.4f} t_mean {m7:.4f} | C8 bunches {len(wb)} photons {wb.sum():.1f} t_rms {r8:.4f} t_mean {m8:.4f} | rms C8/C7 {r8 / r7:.4f} [{lo:.4f},{hi:.4f}] dt {m8 - m7:.4f}"
    )
    print(
        "  C7 bunch weights min/max/median",
        wa.min(),
        wa.max(),
        np.median(wa),
        " C8",
        wb.min(),
        wb.max(),
        np.median(wb),
    )
    print("  C7 t min/max", ta.min(), ta.max(), " C8 t min/max", tb.min(), tb.max())
