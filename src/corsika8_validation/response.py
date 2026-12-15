"""Telescope response of C7 and C8 photons through identical obdeect optics and camera (``c8val response``).

Stages, per pair of blocks (C7 IACT block and C8 Cherenkov block of the same case):

1. ``convert``: ``obdeect stream from-corsika`` (C7 telescope.iact) and ``from-corsika8`` (C8 out dir).
2. ``propagate``: ``obdeect propagation run`` with the site atmosphere (same for both codes).
3. ``optics``: ``obdeect ray-tracing trace-stream`` with a compiled optical model and pointing.
4. ``camera``: ``obdeect camera run`` with a camera model (npz output per telescope event).
5. ``image``: Hillas size, width and length of triggered images (computed here, obdeect has none).
6. ``compare``: C8/C7 ratios of pooled means, 95 % bootstrap over showers, gates of the case.

The obdeect stages need the obdeect venv: run this module in the obdeect image, for example
``scripts/in-obdeect.sh python -m corsika8_validation response ...``. Stages that obdeect cannot
run for the missing input are reported as BLOCKED with the reason; nothing is silently skipped.

Units: lengths m, times ns, angles deg on the command line and rad in the stream/optics,
charges in photoelectrons. The pixel positions are those of the camera model (m).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import gates
from .cases import load_case

# Analysis choices, applied identically to both codes.
MIN_IMAGE_SIZE_PE = 30.0  # images below this charge are not parametrised
MIN_IMAGES_PER_CODE = 100  # fewer images give an INCONCLUSIVE bin (underpowered)
SITE_MATCH_TOLERANCE_M = 25.0  # the transmission table H2 must match the site altitude
PATHLEN_IN_TELESCOPE_M = (
    0.0  # extinction path inside the telescope (no optics path model)
)
MISSING_TAU = 99999.0  # table entry above the valid range of a wavelength
SYNTHETIC_CAMERA = (
    "synthetic"  # --camera-model value for the plumbing camera (not LSTN-01)
)

STAGES = ("convert", "propagate", "optics", "camera", "image", "compare")
BLOCKED = gates.BLOCKED


class ResponseError(RuntimeError):
    """A stage failed for a reason in the inputs or the tools (not a physics gate)."""


# Pure functions ----------------------------------------------------------------


def hillas(x: np.ndarray, y: np.ndarray, charge: np.ndarray) -> dict[str, float]:
    """Hillas parameters of one image from pixel positions and charges (weights >= 0).

    ``size`` is the charge sum, ``length`` and ``width`` the square roots of the larger and
    smaller eigenvalue of the charge-weighted covariance, ``psi`` the major-axis angle [rad]
    from the x axis.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q = np.asarray(charge, dtype=float)
    if not (x.shape == y.shape == q.shape) or x.ndim != 1:
        raise ValueError(
            "x, y and charge must be one-dimensional arrays of equal length"
        )
    if np.any(q < 0) or not np.all(np.isfinite(q)):
        raise ValueError("charges must be finite and not negative")
    size = float(q.sum())
    if size <= 0:
        raise ValueError("image without charge has no Hillas parameters")
    mx = float(np.sum(q * x) / size)
    my = float(np.sum(q * y) / size)
    dx, dy = x - mx, y - my
    sxx = float(np.sum(q * dx * dx) / size)
    syy = float(np.sum(q * dy * dy) / size)
    sxy = float(np.sum(q * dx * dy) / size)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, tr / 2.0 - disc
    psi = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    return {
        "size": size,
        "cog_x": mx,
        "cog_y": my,
        "length": math.sqrt(max(l1, 0.0)),
        "width": math.sqrt(max(l2, 0.0)),
        "psi": psi,
    }


def transmission_table_from_ecsv(path: str | Path, site_altitude_m: float) -> str:
    """Convert the sim_telarray atmospheric transmission ECSV (long format) to the obdeect table.

    The ECSV columns are wavelength [nm], altitude [km a.s.l.] and extinction, which is the
    vertical optical depth between H2 (the observatory level) and the altitude. The output is
    the extinction-table format of obdeect propagation: a ``# H2= ..., H1= ...`` header and one
    row per integer wavelength. The H2 of the file must match ``site_altitude_m`` within
    SITE_MATCH_TOLERANCE_M. Altitudes missing at the top of a wavelength's range become
    MISSING_TAU; a gap below a present altitude is an error.
    """
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"observatory_level:.*?value:\s*([0-9.]+)", text, flags=re.DOTALL)
    if match is None:
        raise ResponseError(f"{path}: no observatory_level in the ECSV metadata")
    h2_km = float(match.group(1))
    if abs(h2_km * 1000.0 - site_altitude_m) > SITE_MATCH_TOLERANCE_M:
        raise ResponseError(
            f"{path}: H2 = {h2_km * 1000:.1f} m does not match the site altitude "
            f"{site_altitude_m:.1f} m"
        )
    rows: dict[float, dict[float, float]] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 3 or parts[0] == "wavelength":
            continue
        wl, alt, ext = (float(p) for p in parts)
        rows.setdefault(wl, {})[alt] = ext
    if not rows:
        raise ResponseError(f"{path}: no data rows")
    heights = sorted({alt for per in rows.values() for alt in per})
    # obdeect tables hold integer wavelengths in [0, 1000) nm
    wavelengths = [wl for wl in sorted(rows) if wl < 1000.0]
    steps = np.diff(wavelengths)
    if not np.allclose(steps, 1.0):
        raise ResponseError(f"{path}: wavelengths must be consecutive integers [nm]")
    for wl in wavelengths:
        present = sorted(rows[wl])
        if present != heights[: len(present)]:
            raise ResponseError(
                f"{path}: wavelength {wl:g} nm lacks an altitude below one present"
            )
    lines = [
        "# obdeect extinction table converted from the simulation-models ECSV",
        "# tau(lambda, h) = optical depth between H2 and h (ECSV column extinction)",
        f"# H2= {h2_km:.6f}, H1= " + " ".join(f"{h:.6f}" for h in heights),
    ]
    for wl in wavelengths:
        # the file leaves out the altitudes above its valid range; obdeect's fixtures mark them 99999
        values = [f"{rows[wl].get(h, MISSING_TAU):.6f}" for h in heights]
        lines.append(f"{int(wl):10d} " + " ".join(values))
    return "\n".join(lines) + "\n"


def synthetic_camera_model(
    radius_m: float = 1.1, pitch_m: float = 0.05
) -> dict[str, Any]:
    """A hexagonal camera in the obdeect camera schema, for plumbing checks only.

    It is NOT the LSTN-01 camera: its pixels, electronics and trigger are chosen for a
    working chain. Results with it are recorded, not gated.
    """
    if radius_m <= 0 or pitch_m <= 0:
        raise ValueError("radius and pitch must be positive")

    def pulse() -> dict[str, list[float]]:
        x = [0.5 * i for i in range(17)]
        return {"x": x, "y": [math.exp(-0.5 * (t - 2.0) ** 2) for t in x]}

    pts = []
    n_max = int(radius_m / pitch_m) + 2
    for i in range(-n_max, n_max + 1):
        for j in range(-n_max, n_max + 1):
            x = pitch_m * (i + 0.5 * j)
            y = pitch_m * (math.sqrt(3.0) / 2.0) * j
            if math.hypot(x, y) <= radius_m:
                pts.append((x, y))
    n = len(pts)
    gain = {
        "pulse_shape": pulse(),
        "pedestal": 400.0,
        "noise": 0.0,
        "max_signal": 4095.0,
    }
    return {
        "schema": "obdeect.camera.model",
        "schema_version": "0.1.0",
        "name": "synthetic-hex",
        "pixel_shape": "hexagon",
        "pixel_size": pitch_m,
        "pixel_rotation": 0.0,
        "pixels": {
            "x": [p[0] for p in pts],
            "y": [p[1] for p in pts],
            "z": [0.0] * n,
            "nx": [0.0] * n,
            "ny": [0.0] * n,
            "nz": [1.0] * n,
            "id": list(range(n)),
            "module": [0] * n,
            "enabled": [1] * n,
            "qe_scale": [1.0] * n,
            "gain_scale": [1.0] * n,
            "nsb_rate": [0.0] * n,
            "time_offset": [0.0] * n,
        },
        "detection": {
            "quantum_efficiency": {"x": [300.0, 400.0, 600.0], "y": [0.2, 0.3, 0.1]},
            "filter": None,
            "light_guide": None,
            "collection_efficiency": 1.0,
        },
        "spe": {
            "amplitude_pdf": {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 0.0]},
            "time_jitter": 0.0,
        },
        "electronics": {
            "sampling_rate": 1.0,
            "n_samples": 40,
            "readout_offset": -10.0,
            "analog_step": 0.25,
            "trace_start": -20.0,
            "trace_length": 120.0,
            "gains": [{**gain, "amplitude": 10.0}, {**gain, "amplitude": 0.5}],
        },
        "trigger": {
            "kind": "analog_sum",
            "groups": [
                {"pixels": list(range(n)), "required": [0] * n, "multiplicity": 2}
            ],
            "pulse_shape": pulse(),
            "amplitude": 2.0,
            "threshold": 20.0,
            "clipping": 0.0,
            "gate_length": 4.0,
            "hysteresis": 0.0,
            "time_step": 0.25,
            "delay": 0.0,
        },
        "provenance": {
            "model_version": "synthetic",
            "telescope": "SYNTHETIC",
            "parameters": {},
        },
    }


def images_from_npz(
    path: str | Path, pixel_x: np.ndarray, pixel_y: np.ndarray, n_showers: int
) -> dict[str, Any]:
    """Per-shower image lists from a camera npz, grouped by event (shower) number.

    Returns ``triggers`` (per shower: triggered telescope events, one count each) and
    ``hillas`` (per shower: arrays of size, width, length of triggered images with at least
    MIN_IMAGE_SIZE_PE). Showers without telescope events are padded so that every one of the
    ``n_showers`` showers appears once.
    """
    with np.load(path, allow_pickle=False) as data:
        event = np.asarray(data["event"])
        triggered = np.asarray(data["triggered"], dtype=bool)
        pe = np.asarray(data["pe_pixel"], dtype=float)
    if pe.shape[1] != len(pixel_x):
        raise ResponseError(
            f"{path}: {pe.shape[1]} pixels in the output, {len(pixel_x)} in the camera model"
        )
    groups: dict[int, dict[str, list]] = {}
    for row in range(len(event)):
        g = groups.setdefault(
            int(event[row]), {"n": [], "size": [], "width": [], "length": []}
        )
        if not triggered[row]:
            g["n"].append(1)
            continue
        g["n"].append(1)
        q = pe[row]
        if q.sum() < MIN_IMAGE_SIZE_PE:
            continue
        h = hillas(pixel_x, pixel_y, q)
        g["size"].append(h["size"])
        g["width"].append(h["width"])
        g["length"].append(h["length"])
    if len(groups) > n_showers:
        raise ResponseError(
            f"{path}: {len(groups)} showers in the output, {n_showers} expected"
        )
    counts = {k: 0 for k in groups}
    for row in range(len(event)):
        if triggered[row]:
            counts[int(event[row])] += 1
    triggers = [np.array([float(counts[k])]) for k in sorted(groups)]
    hill: dict[str, list[np.ndarray]] = {"size": [], "width": [], "length": []}
    for key in sorted(groups):
        for name, column in hill.items():
            column.append(np.asarray(groups[key][name], dtype=float))
    pad = n_showers - len(groups)
    for _ in range(pad):
        triggers.append(np.array([0.0]))
        for column in hill.values():
            column.append(np.zeros(0))
    return {"triggers": triggers, "hillas": hill, "n_telescope_events": len(event)}


def ratio_of_pooled_means(
    c7_sub: Sequence[np.ndarray], c8_sub: Sequence[np.ndarray]
) -> float:
    """Mean of the values of all showers of C8 over the same mean for C7 (NaN if one is empty)."""
    a = (
        np.concatenate([np.asarray(s, dtype=float) for s in c8_sub])
        if len(c8_sub)
        else np.zeros(0)
    )
    b = (
        np.concatenate([np.asarray(s, dtype=float) for s in c7_sub])
        if len(c7_sub)
        else np.zeros(0)
    )
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(a.mean() / b.mean())


def trigger_rate_ratio(
    c7_sub: Sequence[np.ndarray], c8_sub: Sequence[np.ndarray]
) -> float:
    """Triggered telescope events per shower, C8 over C7 (each shower counts once)."""
    a = float(sum(float(np.sum(s)) for s in c8_sub)) / max(len(c8_sub), 1)
    b = float(sum(float(np.sum(s)) for s in c7_sub)) / max(len(c7_sub), 1)
    if b <= 0 or a <= 0:
        return float("nan")
    return a / b


def compare_images(
    c7: dict[str, Any],
    c8: dict[str, Any],
    gate_list: Sequence[dict[str, Any]],
    n_boot: int = gates.DEFAULT_BOOTSTRAP,
    seed: int = gates.DEFAULT_SEED,
) -> dict[str, Any]:
    """Metric rows (value and 95 % bootstrap interval) and the gate evaluation.

    ``c7``/``c8`` are the outputs of :func:`images_from_npz` pooled over blocks, with one entry
    per shower. A bin with fewer than MIN_IMAGES_PER_CODE images in either code is flagged
    underpowered, which gives INCONCLUSIVE.
    """
    rows: list[dict[str, Any]] = []
    specs = [
        (
            "hillas_size_ratio",
            c7["hillas"]["size"],
            c8["hillas"]["size"],
            ratio_of_pooled_means,
        ),
        (
            "hillas_width_ratio",
            c7["hillas"]["width"],
            c8["hillas"]["width"],
            ratio_of_pooled_means,
        ),
        (
            "hillas_length_ratio",
            c7["hillas"]["length"],
            c8["hillas"]["length"],
            ratio_of_pooled_means,
        ),
        ("trigger_rate_ratio", c7["triggers"], c8["triggers"], trigger_rate_ratio),
    ]
    n7_img = sum(len(s) for s in c7["hillas"]["size"])
    n8_img = sum(len(s) for s in c8["hillas"]["size"])
    under = min(n7_img, n8_img) < MIN_IMAGES_PER_CODE
    for metric, s7, s8, stat in specs:
        value = stat(s7, s8)
        lo, hi = gates.bootstrap_interval(stat, s7, s8, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "metric": metric,
                "bin": {},
                "value": value,
                "lo": lo,
                "hi": hi,
                "underpowered": under and metric != "trigger_rate_ratio",
                "c7_showers": len(s7),
                "c8_showers": len(s8),
            }
        )
    result = gates.evaluate(gate_list, rows)
    return {"rows": rows, "gates": result, "images": {"c7": n7_img, "c8": n8_img}}


def _pooled(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate per-block image dicts into one per-shower dict."""
    out: dict[str, Any] = {
        "triggers": [],
        "hillas": {"size": [], "width": [], "length": []},
    }
    for part in parts:
        out["triggers"].extend(part["triggers"])
        for name in out["hillas"]:
            out["hillas"][name].extend(part["hillas"][name])
    return out


# Subprocess stages --------------------------------------------------------------


def _run(
    cmd: list[str], out_path: Path | None = None, log: list[str] | None = None
) -> subprocess.CompletedProcess:
    if log is not None:
        log.append(" ".join(cmd))
    if out_path is None:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    else:
        with open(out_path, "wb") as handle:
            proc = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.PIPE, check=False
            )
    if proc.returncode != 0:
        err = proc.stderr.decode() if isinstance(proc.stderr, bytes) else proc.stderr
        raise ResponseError(
            f"{' '.join(cmd[:3])} failed ({proc.returncode}): {err.strip()[-600:]}"
        )
    return proc


def _events_in_stream(pst: Path, log: list[str]) -> int:
    proc = _run(["obdeect", "stream", "cat", "--summary", str(pst)], log=log)
    match = re.search(r"^\s*event\s+(\d+)\s*$", proc.stdout, flags=re.MULTILINE)
    if match is None:
        raise ResponseError(f"{pst}: no event count in the stream summary")
    return int(match.group(1))


def obdeect_version() -> str:
    """The versions printed by ``obdeect --version`` (empty if obdeect is not available)."""
    if shutil.which("obdeect") is None:
        return ""
    proc = subprocess.run(
        ["obdeect", "--version"], capture_output=True, text=True, check=False
    )
    return proc.stdout.strip()


def _block_pairs(
    c7_root: Path | None, c8_root: Path | None
) -> list[tuple[str, Path, Path]]:
    if c7_root is None or c8_root is None:
        raise ResponseError("both --c7-root and --c8-root are needed")
    c7_blocks = {
        p.parent.name: p for p in sorted(c7_root.glob("block-*/telescope.iact"))
    }
    c8_blocks = {
        p.parents[2].name: p
        for p in sorted(c8_root.glob("block-*/out/cherenkov/light.parquet"))
    }
    pairs = []
    for name in sorted(set(c7_blocks) & set(c8_blocks)):
        pairs.append((name, c7_blocks[name], c8_blocks[name].parents[1]))
    if not pairs:
        raise ResponseError("no block present in both roots")
    return pairs


def run_response(args: argparse.Namespace) -> dict[str, Any]:
    case = load_case(args.case)
    if case.get("kind") != "response":
        raise ResponseError(f"{args.case}: not a response case")
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    stages: dict[str, dict[str, str]] = {
        s: {"status": "NOT RUN", "reason": ""} for s in STAGES
    }
    blocked_reason = None

    if args.optical_model is None:
        blocked_reason = "no optical model for LSTN-01 (give --optical-model, compile with obdeect ray-tracing compile)"
    if args.camera_model is None:
        cam_reason = (
            "no obdeect camera model for LSTN-01 8.0.0: the simtools exporter "
            "(simtools camera/backends/obdeect/model.py export_camera_model) needs resolved "
            "parameters, and simtools is not installed in any image or the obdeect venv"
        )
    else:
        cam_reason = ""
    pairs = _block_pairs(args.c7_root, args.c8_root)
    if args.blocks:
        keep = set(args.blocks)
        pairs = [p for p in pairs if p[0].removeprefix("block-") in keep]

    transmission = _prepare_transmission(args, out)
    per_block: list[dict[str, Any]] = []
    pixel_xy: tuple[np.ndarray, np.ndarray] | None = None
    camera_path = None
    if args.camera_model == SYNTHETIC_CAMERA:
        camera_path = out / "camera" / "synthetic-camera.json"
        camera_path.parent.mkdir(parents=True, exist_ok=True)
        camera_path.write_text(
            json.dumps(synthetic_camera_model()) + "\n", encoding="utf-8"
        )
    elif args.camera_model is not None:
        camera_path = Path(args.camera_model)
    if camera_path is not None:
        cam = json.loads(camera_path.read_text(encoding="utf-8"))
        px = cam["pixels"]
        pixel_xy = (np.asarray(px["x"], float), np.asarray(px["y"], float))

    stage_err: dict[str, str] = {}
    for name, c7_file, c8_dir in pairs:
        bdir = out / "blocks" / name
        bdir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {"block": name}
        try:
            c7_pst, c8_pst = bdir / "c7.pst", bdir / "c8.pst"
            _run(["obdeect", "stream", "from-corsika", str(c7_file)], c7_pst, log)
            _run(
                ["obdeect", "stream", "from-corsika8", str(c8_dir), "-o", str(c8_pst)],
                None,
                log,
            )
            stages["convert"]["status"] = "RECORDED"
            entry["events"] = {
                "c7": _events_in_stream(c7_pst, log),
                "c8": _events_in_stream(c8_pst, log),
            }
        except ResponseError as exc:
            stage_err["convert"] = str(exc)
            per_block.append(entry)
            continue
        if transmission is None:
            per_block.append(entry)
            continue
        try:
            for code in ("c7", "c8"):
                src = bdir / f"{code}.pst"
                prop = bdir / f"{code}-prop.pst"
                _run(
                    [
                        "obdeect",
                        "propagation",
                        "run",
                        "--transmission",
                        str(transmission),
                        "--site-altitude",
                        str(args.site_altitude),
                        "--pathlen",
                        str(PATHLEN_IN_TELESCOPE_M),
                        "--seed",
                        str(args.seed),
                        "-i",
                        str(src),
                        "-o",
                        str(prop),
                    ],
                    None,
                    log,
                )
            stages["propagate"]["status"] = "RECORDED"
        except ResponseError as exc:
            stage_err["propagate"] = str(exc)
            per_block.append(entry)
            continue
        if args.optical_model is None:
            per_block.append(entry)
            continue
        try:
            for code in ("c7", "c8"):
                _run(
                    [
                        "obdeect",
                        "ray-tracing",
                        "trace-stream",
                        "--model",
                        str(args.optical_model),
                        "--seed",
                        str(args.seed),
                        "--pointing-zenith-deg",
                        str(args.pointing_zenith_deg),
                        "--pointing-azimuth-deg",
                        str(args.pointing_azimuth_deg),
                        "-i",
                        str(bdir / f"{code}-prop.pst"),
                        "-o",
                        str(bdir / f"{code}-cam.pst"),
                    ],
                    None,
                    log,
                )
            stages["optics"]["status"] = "RECORDED"
        except ResponseError as exc:
            stage_err["optics"] = str(exc)
            per_block.append(entry)
            continue
        if camera_path is None:
            per_block.append(entry)
            continue
        try:
            for code in ("c7", "c8"):
                _run(
                    [
                        "obdeect",
                        "camera",
                        "run",
                        str(camera_path),
                        "--seed",
                        str(args.seed),
                        "-i",
                        str(bdir / f"{code}-cam.pst"),
                        "--output",
                        str(bdir / f"{code}.npz"),
                    ],
                    None,
                    log,
                )
            stages["camera"]["status"] = "RECORDED"
        except ResponseError as exc:
            stage_err["camera"] = str(exc)
        per_block.append(entry)

    # the optical stage and the camera stage are reported by what ran
    if args.optical_model is None:
        stages["optics"] = {"status": BLOCKED, "reason": blocked_reason}
    if args.camera_model is None:
        stages["camera"] = {"status": BLOCKED, "reason": cam_reason}
    if transmission is None:
        stages["propagate"] = {
            "status": BLOCKED,
            "reason": "no atmospheric transmission table",
        }
    for stage, msg in stage_err.items():
        stages[stage] = {"status": "ERROR", "reason": msg}

    result: dict[str, Any] = {
        "case": case["id"],
        "obdeect": obdeect_version(),
        "camera_model": args.camera_model or None,
        "camera_is_synthetic": args.camera_model == SYNTHETIC_CAMERA,
        "optical_model": str(args.optical_model) if args.optical_model else None,
        "transmission": str(transmission) if transmission else None,
        "pointing_deg": [args.pointing_zenith_deg, args.pointing_azimuth_deg],
        "site_altitude_m": args.site_altitude,
        "seed": args.seed,
        "blocks": per_block,
        "commands": log,
        "stages": stages,
    }

    have_npz = pixel_xy is not None and all(
        (out / "blocks" / b["block"] / "c7.npz").exists()
        and (out / "blocks" / b["block"] / "c8.npz").exists()
        for b in per_block
        if "events" in b
    )
    if have_npz and pairs:
        parts: dict[str, list[dict[str, Any]]] = {"c7": [], "c8": []}
        for b in per_block:
            for code in ("c7", "c8"):
                npz = out / "blocks" / b["block"] / f"{code}.npz"
                parts[code].append(
                    images_from_npz(npz, pixel_xy[0], pixel_xy[1], b["events"][code])
                )
        c7, c8 = _pooled(parts["c7"]), _pooled(parts["c8"])
        stages["image"] = {"status": "RECORDED", "reason": ""}
        comparison = compare_images(c7, c8, case["gates"], n_boot=args.bootstrap)
        result["metrics"] = comparison["rows"]
        result["images"] = comparison["images"]
        if result["camera_is_synthetic"]:
            # gates apply to the LSTN-01 camera only; the synthetic camera checks the chain
            stages["compare"] = {
                "status": "RECORDED",
                "reason": "synthetic camera: gates not applied",
            }
            result["gates"] = {"status": gates.RECORDED, "gates": []}
        else:
            stages["compare"] = {"status": comparison["gates"]["status"], "reason": ""}
            result["gates"] = comparison["gates"]
    else:
        stages["image"] = stages.get("image", {"status": "NOT RUN", "reason": ""})
        if stages["image"]["status"] == "NOT RUN":
            stages["image"] = {
                "status": BLOCKED,
                "reason": "needs the camera stage output",
            }
        stages["compare"] = {"status": BLOCKED, "reason": "needs the image stage"}

    for name, st in stages.items():
        if st["status"] == "NOT RUN":
            stages[name] = {
                "status": BLOCKED,
                "reason": "not reached: an earlier stage did not run",
            }
    overall = gates.worst([s["status"] for s in stages.values()])
    result["status"] = overall
    (out / "response.json").write_text(
        json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8"
    )
    return result


def _prepare_transmission(args: argparse.Namespace, out: Path) -> Path | None:
    if args.transmission is None:
        return None
    src = Path(args.transmission)
    if src.suffix == ".ecsv":
        dest = out / "atmosphere" / "transmission.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            transmission_table_from_ecsv(src, args.site_altitude), encoding="utf-8"
        )
        return dest
    return src


def markdown_table(result: dict[str, Any]) -> str:
    lines = [
        f"status: {result['status']}",
        "",
        "| stage | status | reason |",
        "|---|---|---|",
    ]
    for name, st in result["stages"].items():
        lines.append(f"| {name} | {st['status']} | {st['reason']} |")
    if result.get("metrics"):
        lines += [
            "",
            "| metric | C8/C7 | 95 % lo | 95 % hi | C7 showers | C8 showers | status |",
            "|---|---|---|---|---|---|---|",
        ]
        gate_status = {g["metric"]: g["status"] for g in result["gates"]["gates"]}
        if result.get("camera_is_synthetic"):
            gate_status = {}  # plumbing camera: no gate labels
        for row in result["metrics"]:
            lines.append(
                f"| {row['metric']} | {row['value']:.4f} | {row['lo']:.4f} | {row['hi']:.4f} | "
                f"{row['c7_showers']} | {row['c8_showers']} | {gate_status.get(row['metric'], '')} |"
            )
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="c8val response",
        description="C7 and C8 photons through identical obdeect optics and camera.",
    )
    p.add_argument("--case", required=True, type=Path, help="response case JSON")
    p.add_argument(
        "--c7-root", type=Path, help="directory with block-NNN/telescope.iact"
    )
    p.add_argument(
        "--c8-root", type=Path, help="directory with block-NNN/out/cherenkov/"
    )
    p.add_argument(
        "--blocks", nargs="*", help="block numbers to use (default: all common)"
    )
    p.add_argument("--optical-model", type=Path, help="compiled optical model JSON")
    p.add_argument(
        "--camera-model",
        help=f"camera model JSON, or '{SYNTHETIC_CAMERA}' for the plumbing camera (not LSTN-01)",
    )
    p.add_argument(
        "--transmission",
        type=Path,
        help="atmospheric transmission: obdeect table, or the simulation-models ECSV",
    )
    p.add_argument(
        "--site-altitude", type=float, default=2156.0, help="observation level [m]"
    )
    p.add_argument("--pointing-zenith-deg", type=float, default=20.0)
    p.add_argument("--pointing-azimuth-deg", type=float, default=180.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--bootstrap", type=int, default=gates.DEFAULT_BOOTSTRAP)
    p.add_argument("--out", required=True, type=Path, help="output directory")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        result = run_response(args)
    except (ResponseError, ValueError) as exc:
        print(f"c8val response: {exc}", file=sys.stderr)
        return gates.EXIT_CODES[gates.ERROR]
    print(markdown_table(result))
    return gates.EXIT_CODES.get(result["status"], 2)
