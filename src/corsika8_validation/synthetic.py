"""Synthetic segment tables (flag 4) for stage-2 tests. No CORSIKA input is needed.

Atmosphere: n(z) = 1 + 2.9e-4 exp(-z / 8.4 km), z altitude a.s.l. in m. log(n-1) is linear
in z, so the reference's default index interpolation is exact for these tables.
Geometry: z up, x north, y west; a downward track has uz < 0.
Each step is a constant-curvature arc about the vertical axis (direction turns in the
horizontal plane): mean direction = average over the step, chord = path * |average|, so
path_length exceeds the chord for bent steps (flag 1 marks them: end directions are not
given in the synthetic table).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from .segments import (
    FLAG_SYNTHETIC,
    GENERATOR,
    Segment,
    make_meta,
    write_segment_table,
)

N_MINUS_1_SEA = 2.9e-4
SCALE_HEIGHT_M = 8400.0
C_M_PER_NS = 0.299792458
FLAG_END_DIRECTIONS_UNAVAILABLE = 1

PARTICLES = {
    "e-": (11, -1, 0.000511),
    "e+": (-11, 1, 0.000511),
    "mu-": (13, -1, 0.105658),
    "mu+": (-13, 1, 0.105658),
    "p": (2212, 1, 0.938272),
}


def index_of_refraction(z_m: float) -> float:
    return 1.0 + N_MINUS_1_SEA * math.exp(-z_m / SCALE_HEIGHT_M)


def beta(energy_gev: float, mass_gev: float) -> float:
    return math.sqrt(1.0 - (mass_gev / energy_gev) ** 2)


def crossing_altitude(
    energy_gev: float, mass_gev: float, lo_m: float = 1000.0, hi_m: float = 20000.0
) -> float:
    """Altitude where beta * n = 1 at fixed energy (bisection; beta*n decreases with z)."""
    b = beta(energy_gev, mass_gev)

    def f(z: float) -> float:
        return b * index_of_refraction(z) - 1.0

    if f(lo_m) < 0 or f(hi_m) > 0:
        raise ValueError("no threshold crossing in the bracket")
    for _ in range(200):
        mid = 0.5 * (lo_m + hi_m)
        if f(mid) > 0:
            lo_m = mid
        else:
            hi_m = mid
    return 0.5 * (lo_m + hi_m)


def _rotate_z(
    d: tuple[float, float, float], angle: float
) -> tuple[float, float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return (d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2])


def build_track(
    event_id: int,
    track_id: int,
    particle: str,
    energy_gev: float,
    start_m: tuple[float, float, float],
    zenith_deg: float,
    azimuth_deg: float,
    steps: Sequence[tuple[float, float, float]],
    time_start_ns: float = 0.0,
) -> list[Segment]:
    """Segments of one track. `steps` holds (path_m, turning_angle_rad, energy_loss_gev)."""
    pdg, charge, mass = PARTICLES[particle]
    th = math.radians(zenith_deg)
    ph = math.radians(azimuth_deg)
    d_start = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th))
    x, y, z = start_m
    e = energy_gev
    t = time_start_ns
    out: list[Segment] = []
    for index, (path, bend, dloss) in enumerate(steps):
        d_end = _rotate_z(d_start, bend)
        d_mid = _rotate_z(d_start, 0.5 * bend)
        sinc = math.sin(0.5 * bend) / (0.5 * bend) if bend != 0.0 else 1.0
        avg = (d_mid[0] * sinc, d_mid[1] * sinc, d_mid[2])
        navg = math.sqrt(avg[0] ** 2 + avg[1] ** 2 + avg[2] ** 2)
        mean = (avg[0] / navg, avg[1] / navg, avg[2] / navg)
        chord = path * navg
        x1 = x + chord * mean[0]
        y1 = y + chord * mean[1]
        z1 = z + chord * mean[2]
        e1 = max(mass, e - dloss)
        b_mid = beta(0.5 * (e + e1), mass)
        t1 = t + path / (b_mid * C_M_PER_NS)
        flags = FLAG_SYNTHETIC | (FLAG_END_DIRECTIONS_UNAVAILABLE if bend != 0.0 else 0)
        out.append(
            Segment(
                event_id=event_id,
                track_id=track_id,
                segment=index,
                pdg=pdg,
                charge=charge,
                mass_gev=mass,
                x0=x,
                y0=y,
                z0=z,
                x1=x1,
                y1=y1,
                z1=z1,
                ux=mean[0],
                uy=mean[1],
                uz=mean[2],
                e0=e,
                e1=e1,
                t0=t,
                t1=t1,
                path_length=path,
                weight=1.0,
                n0=index_of_refraction(z),
                n1=index_of_refraction(z1),
                flags=flags,
            )
        )
        x, y, z, e, t = x1, y1, z1, e1, t1
        d_start = d_end
    return out


def make_synthetic() -> tuple[list[Segment], dict]:
    """The synthetic set: e+-, mu+-, protons, threshold crossings, bent steps, below threshold."""
    segments: list[Segment] = []
    # electron, vertical (uses the U = V = 0 branch), above threshold everywhere
    segments += build_track(
        1, 1, "e-", 1.0, (0.0, 0.0, 2300.0), 0.0, 0.0, [(100.0, 0.0, 0.02)] * 6
    )
    # positron, slanted
    segments += build_track(
        1, 2, "e+", 0.5, (300.0, -200.0, 2000.0), 25.0, 40.0, [(150.0, 0.0, 0.005)] * 6
    )
    # mu-, slanted, straight steps
    segments += build_track(
        1, 3, "mu-", 12.0, (0.0, 0.0, 6000.0), 35.0, 120.0, [(500.0, 0.0, 0.05)] * 4
    )
    # mu+, bent steps of 2 km (10 mrad and 5 mrad) and one straight step
    segments += build_track(
        1,
        4,
        "mu+",
        20.0,
        (0.0, 0.0, 9000.0),
        30.0,
        75.0,
        [(2000.0, 0.010, 0.2), (2000.0, 0.005, 0.2), (2000.0, 0.0, 0.2)],
    )
    # mu-, below threshold at all altitudes (EXIT1 for every segment)
    segments += build_track(
        1, 5, "mu-", 1.0, (500.0, 500.0, 3000.0), 0.0, 0.0, [(200.0, 0.0, 0.01)] * 2
    )
    # proton across the threshold altitude at 60 GeV (beta n = 1 inside step 2)
    zc = crossing_altitude(60.0, PARTICLES["p"][2])
    segments += build_track(
        2, 1, "p", 60.0, (0.0, 0.0, zc + 300.0), 0.0, 0.0, [(200.0, 0.0, 0.001)] * 3
    )
    # electron, slanted at 60 degrees, short steps
    segments += build_track(
        2, 2, "e-", 5.0, (-400.0, 100.0, 2600.0), 60.0, 200.0, [(80.0, 0.0, 0.01)] * 4
    )
    # mu-, threshold crossing at 8 GeV, steps of 1 km
    zm = crossing_altitude(8.0, PARTICLES["mu-"][2])
    segments += build_track(
        2, 3, "mu-", 8.0, (0.0, 0.0, zm + 500.0), 45.0, 10.0, [(1000.0, 0.0, 0.01)] * 2
    )
    meta = make_meta(
        generator=GENERATOR,
        source={
            "file": None,
            "sha256": None,
            "code_revision": None,
            "description": "synthetic (c8val segments synth)",
        },
        atmosphere={
            "file": None,
            "sha256": None,
            "description": "n-1 = 2.9e-4 exp(-z/8.4 km), z in m a.s.l.",
        },
        time_zero="synthetic clock, t = 0 at the first segment of each track",
    )
    return segments, meta


def write_synthetic(out_dir: str | Path) -> list[Path]:
    segments, meta = make_synthetic()
    path = Path(out_dir) / "synthetic.csv"
    write_segment_table(path, segments, meta)
    return [path, path.with_name("synthetic.meta.json")]
