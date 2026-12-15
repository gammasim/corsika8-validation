"""Analytic Frank-Tamm Cherenkov yield and threshold (validation plan 2b, Fig. 2.7 analogue).

Yield per unit path length of a charge z particle in the band [lambda_1, lambda_2], dispersion
ignored (as in CORSIKA7 CERENK):

    dN/dx = 2 pi alpha z^2 (1/lambda_1 - 1/lambda_2) (1 - 1/(beta^2 n^2))

with cos theta_c = 1/(beta n) and the emission exists only for beta n > 1. Band 240-1000 nm
(CTA cards CWAVLG 240 1000). alpha = 1/137.0359991 (same constant as cerenk_ref.ALPHA_INV).

Refractive index: atmprof column 4 (n - 1) per altitude a.s.l., interpolated log-linearly in
altitude (the same form as cerenk_ref.loglinear_index between segment end points).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

ALPHA = 1.0 / 137.0359991
WL_MIN_M = 240e-9
WL_MAX_M = 1000e-9
M_PER_CM = 0.01
MASS_GEV = {"e": 0.00051099893, "mu": 0.105658375, "p": 0.938272088}

IndexFunction = Callable[[float], float]


def beta_from_energy(energy_gev: float, mass_gev: float) -> float:
    """beta of a particle with total energy E [GeV] and mass m [GeV]."""
    if energy_gev < mass_gev:
        raise ValueError("total energy below mass")
    return math.sqrt((1.0 - mass_gev / energy_gev) * (1.0 + mass_gev / energy_gev))


def sin2_theta_c(beta: float, n: float) -> float:
    """1 - 1/(beta n)^2; negative below threshold."""
    return 1.0 - 1.0 / (beta * n) ** 2


def cos_theta_c(beta: float, n: float) -> float:
    """cos theta_c = 1/(beta n); only meaningful above threshold (beta n > 1)."""
    return 1.0 / (beta * n)


def dndx_per_m(
    beta: float,
    n: float,
    charge: int = 1,
    wl_min_m: float = WL_MIN_M,
    wl_max_m: float = WL_MAX_M,
) -> float:
    """Frank-Tamm yield per metre of path [1/m]; zero below threshold."""
    s2 = sin2_theta_c(beta, n)
    if s2 <= 0.0:
        return 0.0
    band = 1.0 / wl_min_m - 1.0 / wl_max_m
    return 2.0 * math.pi * ALPHA * charge * charge * band * s2


def threshold_energy_gev(mass_gev: float, n: float) -> float:
    """Total energy at beta n = 1: E = m n / sqrt(n^2 - 1)."""
    if n <= 1.0:
        raise ValueError("refractive index must exceed 1")
    return mass_gev * n / math.sqrt(n * n - 1.0)


def threshold_scale(energy_gev: float, mass_gev: float) -> float:
    """Threshold-crossing scale (m/E)^2 used to define 'away from threshold'.

    A bunch whose sin^2 theta_c exceeds 10 times this scale is away from threshold (see
    tracks.compare_yield). This is a choice of the validation, documented in the plan notes.
    """
    return (mass_gev / energy_gev) ** 2


class IndexProfile:
    """n(h) from an atmprof table (column 4 = n - 1), log-linear in altitude."""

    def __init__(self, height_m: Sequence[float], n_minus_1: Sequence[float]):
        self.height_m = np.asarray(height_m, dtype=np.float64)
        self.n_minus_1 = np.asarray(n_minus_1, dtype=np.float64)
        if self.height_m.size < 2 or np.any(np.diff(self.height_m) <= 0):
            raise ValueError("height column must be increasing with at least two rows")
        if np.any(self.n_minus_1 <= 0):
            raise ValueError("n - 1 must be positive")

    def n(self, z_m: float) -> float:
        z = float(z_m)
        if z < self.height_m[0] or z > self.height_m[-1]:
            raise ValueError(f"height {z} m outside the atmosphere table")
        return 1.0 + math.exp(
            float(np.interp(z, self.height_m, np.log(self.n_minus_1)))
        )


def read_index_profile(path: str | Path) -> IndexProfile:
    """Heights [m] and n-1 from an atmprof file (columns: alt km, rho, thick, n-1)."""
    h, nm1 = [], []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 4:
            continue
        try:
            h.append(1000.0 * float(p[0]))
            nm1.append(float(p[3]))
        except ValueError:
            continue
    if len(h) < 2:
        raise ValueError(f"no n-1 column in {path}")
    return IndexProfile(h, nm1)


def loglinear_index(z0_m: float, n0: float, z1_m: float, n1: float) -> IndexFunction:
    """n(z) log-linear in altitude between two end points (cerenk_ref.loglinear_index form)."""
    a0, a1 = n0 - 1.0, n1 - 1.0

    def index(z_m: float) -> float:
        if z1_m == z0_m:
            return n0
        frac = (z_m - z0_m) / (z1_m - z0_m)
        return 1.0 + a0 ** (1.0 - frac) * a1**frac

    return index


def threshold_table(
    profile: IndexProfile, heights_m: Sequence[float], mass_gev: dict[str, float]
) -> list[dict[str, float]]:
    """Threshold energy [GeV] per particle and height (Fig. 2.7 analogue)."""
    rows = []
    for h in heights_m:
        n = profile.n(h)
        row: dict[str, float] = {"height_m": float(h), "n": n}
        for name, m in mass_gev.items():
            row[f"E_threshold_{name}_gev"] = threshold_energy_gev(m, n)
        rows.append(row)
    return rows


def integrate_yield(
    e0_gev: float,
    e1_gev: float,
    mass_gev: float,
    z0_m: float,
    z1_m: float,
    path_m: float,
    index: IndexFunction,
    charge: int = 1,
    points: int = 32,
) -> float:
    """Expected photons of a straight segment: integral of dN/dx along the path.

    Energy and altitude are linear in the path length; Gauss-Legendre quadrature.
    """
    if path_m <= 0:
        return 0.0
    xs, ws = np.polynomial.legendre.leggauss(points)
    total = 0.0
    for x, w in zip(xs, ws):
        frac = 0.5 * (x + 1.0)
        energy = e0_gev + (e1_gev - e0_gev) * frac
        z = z0_m + (z1_m - z0_m) * frac
        beta = beta_from_energy(energy, mass_gev)
        total += 0.5 * w * dndx_per_m(beta, index(z), charge)
    return total * path_m


def yield_per_segment(
    e0_gev: float,
    e1_gev: float,
    mass_gev: float,
    z0_m: float,
    z1_m: float,
    path_m: float,
    n0: float,
    n1: float,
    charge: int = 1,
) -> float:
    """integrate_yield with the reference's index model (log-linear between end points)."""
    index = loglinear_index(z0_m, n0, z1_m, n1)
    return integrate_yield(
        e0_gev, e1_gev, mass_gev, z0_m, z1_m, path_m, index, charge=charge
    )
