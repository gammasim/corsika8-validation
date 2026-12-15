import json
import sys

E = "/lustre/fs24/group/cta/users/maierg/corsika8/results/showers/exp2"
tags = sys.argv[1:]
for t in tags:
    with open(f"{E}/{t}/metrics.json") as fh:
        d = json.load(fh)["metrics"]
    print("==", t)
    keep = {}
    for r in d:
        b = r.get("bin", {})
        if (
            r["metric"] in ("lp_density_ratio", "lp_t_rms_ratio", "lp_t_mean_diff_ns")
            and b.get("r_hi_m") in (50.0, 100.0, 200.0, 300.0, 450.0)
            and b.get("r_lo_m") in (0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)
            and (
                b.get("r_hi_m") in (50.0, 100.0)
                or (
                    b.get("r_lo_m"),
                    b.get("r_hi_m"),
                )
                in [
                    (100.0, 200.0),
                    (200.0, 300.0),
                    (0.0, 300.0),
                    (300.0, 450.0),
                    (150.0, 200.0),
                    (250.0, 300.0),
                    (0.0, 50.0),
                ]
            )
        ):
            print(
                f"  {r['metric']:20s} [{b.get('r_lo_m')},{b.get('r_hi_m')}) {r['value']:.4f} [{r.get('lo', float('nan')):.4f}, {r.get('hi', float('nan')):.4f}]"
            )
        if r["metric"] in ("light_ratio", "xmax_diff_gcm2"):
            print(
                f"  {r['metric']}: {r['value']:.4f} [{r.get('lo', float('nan')):.4f}, {r.get('hi', float('nan')):.4f}]"
            )
