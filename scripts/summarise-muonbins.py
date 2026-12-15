import glob
import json
import os

D = "/lustre/fs24/group/cta/users/maierg/corsika8/results/muonbins"
rows = []
for f in sorted(glob.glob(f"{D}/bending.*.json") + glob.glob(f"{D}/shower.*.json")):
    name = os.path.basename(f)[:-5]
    with open(f) as fh:
        m = json.load(fh)
    get = lambda k, m=m: next((r for r in m if r["metric"] == k), None)
    rad, wid = get("ring_radius_ratio"), get("ring_width_68_ratio")
    lb = [
        r
        for r in m
        if r["metric"] == "light_per_impact_bin_ratio"
        and r["value"] is not None
        and r["bin"]["d_hi_m"] <= 160
    ]
    dev = max(lb, key=lambda r: abs(r["value"] - 1)) if lb else None
    a7, a8, dt = (
        get("anchor_c7_ns"),
        get("anchor_c8_ns"),
        get("ring_time_c8_minus_c7_ns"),
    )
    n7 = (
        get("showers_with_impact")["value"]
        if False
        else [r for r in m if r["metric"] == "showers_with_impact"]
    )
    f_ = lambda r: (
        "-"
        if r is None
        else f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] {r['verdict']}"
    )
    rows.append(
        f"| {name} | {int(n7[0]['value'])}/{int(n7[1]['value'])} | {rad['bin']['radius_c7_m']:.1f} / {rad['bin']['radius_c8_m']:.1f} | {f_(rad)} | {wid['value']:.3f} [{wid['lo']:.3f}, {wid['hi']:.3f}] | "
        f"{'-' if dev is None else f'{dev["value"] - 1:+.3f} (bin {dev["bin"]["d_lo_m"]:.0f}-{dev["bin"]["d_hi_m"]:.0f} m)'} | {a7['value']:+.2f} [{a7['lo']:+.2f}, {a7['hi']:+.2f}] | {a8['value']:+.2f} [{a8['lo']:+.2f}, {a8['hi']:+.2f}] | {dt['value']:+.3f} [{dt['lo']:+.3f}, {dt['hi']:+.3f}] {dt['verdict']} |"
    )
hdr = (
    "| case | showers c7/c8 | R c7 / c8 (m) | ring radius C8/C7 [95 %] verdict (gate 0.99-1.01) | width68 C8/C7 [95 %] | max light-bin dev, bins <=160 m | anchor C7 (ns) | anchor C8 (ns) | ring-centre dt C8-C7 (ns) |\n"
    "|---|---|---|---|---|---|---|---|---|"
)
out = hdr + "\n" + "\n".join(rows) + "\n"
with open(f"{D}/summary.md", "w") as fh:
    fh.write(out)
print(out)
