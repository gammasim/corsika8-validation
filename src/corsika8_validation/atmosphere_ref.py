"""Python reference for atmosphere and refraction (validation plan section 2a).

Contents, with the CORSIKA7 sources they follow (corsika7/bernlohr/atmo.c unless noted):

- ``read_atmprof``: atmprof table reader, 4 or 7 columns (atmo.c init_atmosphere_from_text_file).
- ``natural_spline`` / ``spline_eval``: rpolator.c set_1d_cubic_params (2740) and rpol_cspline (2896).
- ``C7Atmosphere``: the tabulated path of atmo.c: init_common_atmosphere (790), init_fast_interpolation
  (553), init_refraction_tables (426), rhofx_ (1393), thickx_ (1446), refim1x_ (1513), refidx_ (1561),
  trace_ray_planar (336), raybnd_ (1691).
- ``Fit5``: the CORSIKA 5-layer EGS fit, T(h) = a + b exp(-h/c) (layers 1-4) and a - h/c (layer 5),
  rho = -dT/dh; parameters parsed from the "Results of the atmosphere fit" block (atmo.c 2598-2601).
- ``snell_trace``: independent fine-step Snell ray tracer in a plane-parallel atmosphere.
- ``slant_planar`` / ``slant_spherical``: flat and spherical (R = 6371 km) slant depth.

Units: the C7 port keeps CORSIKA units internally (cm, g/cm^2, g/cm^3, ns) so that it can be
compared line by line with C7. The public methods of ``C7Atmosphere`` take metres where stated.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VC_CM_NS = 29.9792458  # atmo.c:  vacuum speed of light [cm/ns]
VC_M_NS = VC_CM_NS / 100.0
ETADSN_CORSIKA = (
    0.000283 * 994186.38 / 1222.656
)  # atmo.c:317 and 432 (CORSIKA default (n-1)/rho)
MAX_FAST_PROFILE = 40000  # atmo.c:249
MAX_PROFILE = 120  # atmo.c:209
EARTH_RADIUS_M = 6371000.0  # corsika8-gm corsika/framework/core/PhysicalConstants.hpp:73 (EarthRadius::Mean)
TRACE_STEP_CM = 250.0  # atmo.c init_refraction_tables: trace_ray_planar step 2.5e2 cm


# --------------------------------------------------------------------------- profile table


@dataclass(frozen=True)
class AtmProfile:
    """An atmprof table. Altitudes in km, rho in g/cm^3, thickness in g/cm^2, n-1 dimensionless."""

    path: str
    alt_km: np.ndarray
    rho: np.ndarray
    thick: np.ndarray
    n1: np.ndarray
    ncols: int
    dropped_levels: (
        int  # levels removed at the end, as C7 does for rho <= 0 or n-1 <= 0
    )


def read_atmprof(path: str | Path) -> AtmProfile:
    """Read an atmprof table with 4 or 7 whitespace-separated columns.

    Columns: altitude [km], rho [g/cm^3], thickness [g/cm^2], n-1, then (7-column files) T [K],
    p [mbar], pw/p, which are ignored. Lines starting with '#' are comments. As in C7, reading stops
    at the first level with rho <= 0 or n-1 <= 0 (those levels are dropped and counted).
    """
    path = Path(path)
    rows: list[list[float]] = []
    ncols: int | None = None
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) not in (4, 7):
            raise ValueError(
                f"{path}:{lineno}: expected 4 or 7 columns, got {len(fields)}"
            )
        if ncols is None:
            ncols = len(fields)
        elif len(fields) != ncols:
            raise ValueError(
                f"{path}:{lineno}: column count changes from {ncols} to {len(fields)}"
            )
        try:
            rows.append([float(v) for v in fields[:4]])
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: non-numeric entry") from exc
    if ncols is None:
        raise ValueError(f"{path}: no data rows")
    arr = np.array(rows, dtype=float)
    bad = np.nonzero((arr[:, 1] <= 0) | (arr[:, 3] <= 0))[0]
    dropped = 0
    if bad.size:
        dropped = arr.shape[0] - int(bad[0])
        arr = arr[: int(bad[0])]
    if arr.shape[0] < 5:
        raise ValueError(
            f"{path}: at least 5 levels are needed (C7 init_common_atmosphere)"
        )
    if arr.shape[0] > MAX_PROFILE:
        raise ValueError(
            f"{path}: {arr.shape[0]} levels, C7 handles at most {MAX_PROFILE}"
        )
    if np.any(np.diff(arr[:, 0]) <= 0):
        raise ValueError(f"{path}: altitudes must be strictly ascending")
    return AtmProfile(
        path=str(path),
        alt_km=arr[:, 0].copy(),
        rho=arr[:, 1].copy(),
        thick=arr[:, 2].copy(),
        n1=arr[:, 3].copy(),
        ncols=ncols,
        dropped_levels=dropped,
    )


# --------------------------------------------------------------------------- cubic splines


def natural_spline(x, y) -> np.ndarray:
    """Natural cubic spline coefficients, port of rpolator.c set_1d_cubic_params (clamped = 0).

    Returns an (n-1, 4) array with rows (a, b, c, d) per interval, S_j(x) = a + b r + c r^2 + d r^3
    with r = x - x_j. Same algorithm as the C code (Wikipedia pseudocode), in the same order.
    """
    x = [float(v) for v in x]
    a = [float(v) for v in y]
    n = len(x)
    if n < 4:
        raise ValueError("cubic spline needs at least 4 points")
    for i in range(n - 1):
        if x[i + 1] <= x[i]:
            raise ValueError("spline supporting points must be strictly ascending")
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    A = [0.0] * n
    for i in range(1, n - 1):
        A[i] = 3.0 * (a[i + 1] - a[i]) / h[i] - 3.0 * (a[i] - a[i - 1]) / h[i - 1]
    l = [0.0] * n
    M = [0.0] * (n - 1)
    z = [0.0] * n
    l[0] = 1.0
    M[0] = 0.0
    z[0] = 0.0
    for i in range(1, n - 1):
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * M[i - 1]
        M[i] = h[i] / l[i]
        z[i] = (A[i] - h[i - 1] * z[i - 1]) / l[i]
    l[n - 1] = 1.0
    z[n - 1] = 0.0
    c = [0.0] * n
    b = [0.0] * (n - 1)
    d = [0.0] * (n - 1)
    for j in range(n - 2, -1, -1):
        c[j] = z[j] - M[j] * c[j + 1]
        b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    return np.column_stack(
        [np.array(a[:-1]), np.array(b), np.array(c[:-1]), np.array(d)]
    )


def spline_eval(x, y, coef, xp, clip: bool = False) -> np.ndarray:
    """Evaluate a natural cubic spline, port of rpolator.c rpol_cspline (2896) for an array xp.

    Outside [x0, x_{n-1}] the edge value is returned (clip=False), or 0 (clip=True), as in C7.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xp = np.asarray(xp, dtype=float)
    n = x.shape[0]
    k = np.clip(np.searchsorted(x, xp, side="right") - 1, 0, n - 2)
    r = xp - x[k]
    a = coef[k, 0]
    b = coef[k, 1]
    c = coef[k, 2]
    d = coef[k, 3]
    val = ((d * r + c) * r + b) * r + a
    below = xp < x[0]
    above = xp > x[-1]
    if clip:
        return np.where(below | above, 0.0, val)
    return np.where(below, y[0], np.where(above, y[-1], val))


def _rpol_linear(x: np.ndarray, y: np.ndarray, xp: float) -> float:
    """atmo.c raybnd_ vertical branch uses rpol(), linear interpolation (rpolator.c 2388)."""
    return float(np.interp(xp, x, y))


# --------------------------------------------------------------------------- C7 tabulated path


def _trace_planar(
    emlev: np.ndarray, olev: float, za: float, step: float, refidx
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised port of atmo.c trace_ray_planar (336) for an array of emission levels.

    Ray from the higher of (emlev, olev) down to the lower one, path steps of ``step`` cm
    (last step shortened), Snell invariant p = n sin(za). Returns (x, t, s): horizontal
    displacement [cm], time [ns], path length [cm], for each element.
    """
    em = np.asarray(emlev, dtype=float)
    top = np.maximum(em, olev)
    bot = np.minimum(em, olev)
    h = top - bot
    y = top.copy()
    cz0 = math.cos(za)
    sz0 = math.sin(za)
    x = h * math.tan(za)
    n1 = refidx(y)
    p = n1 * sz0
    sz = np.full(em.shape, sz0)
    cz = np.full(em.shape, cz0)
    ss = np.zeros(em.shape)
    t = np.zeros(em.shape)
    active = h > 0.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while np.any(active):
            nstep = np.where(h > step * cz, step, h / cz)
            y2 = y - nstep * cz
            h2 = y2 - bot
            n2 = refidx(np.where(active, y2, y))
            sz2 = p / n2
            cz2 = np.sqrt(1.0 - sz2 * sz2)
            dx = nstep * 0.5 * (sz + sz2)
            x2 = x - dx
            dt = nstep * 0.5 * (n1 + n2) / VC_CM_NS
            ss = np.where(active, ss + nstep, ss)
            t = np.where(active, t + dt, t)
            x = np.where(active, x2, x)
            y = np.where(active, y2, y)
            h = np.where(active, h2, h)
            sz = np.where(active, sz2, sz)
            cz = np.where(active, cz2, cz)
            n1 = np.where(active, n2, n1)
            active = active & (h > 0.0)
    return x, t, ss


class C7Atmosphere:
    """Port of the tabulated atmosphere path of CORSIKA7 atmo.c (ATMOSPHERE 99 with an atmprof table).

    Built once for a profile and an observation level (metres). Methods taking heights use metres
    unless the name ends in ``_cm``.
    """

    def __init__(self, profile: AtmProfile, obslev_m: float):
        if profile.rho[-1] <= 0.0:
            raise ValueError(
                "this port needs a positive density in the top row (exponential top layer)"
            )
        self.profile = profile
        self.obslev_cm = 100.0 * float(obslev_m)
        n = profile.alt_km.shape[0]
        self.n = n
        alt = profile.alt_km * 1e5  # cm
        rho = profile.rho
        thick = profile.thick
        n1 = profile.n1
        self.alt = alt
        self.p_rho = rho
        self.p_thick = thick
        self.p_n1 = n1
        log_rho = np.log(rho)
        log_n1 = np.log(n1)
        log_thick = np.where(
            thick > 0.0, np.log(np.where(thick > 0.0, thick, 1.0)), -1000.0
        )
        self.bottom = alt[0]
        self.top = alt[-1]

        # Exponential top layer, atmo.c init_common_atmosphere (~line 870) and init_fast (~560).
        h2, h1 = alt[-2], alt[-1]
        rho2, rho1 = rho[-2], rho[-1]
        self.hscale = (h1 - h2) / math.log(rho2 / rho1)
        self.rho0 = rho2 / math.exp(-h2 / self.hscale)
        t2 = (
            self.hscale
            * self.rho0
            * (math.exp(-h2 / self.hscale) - math.exp(-h1 / self.hscale))
        )
        self.cfac = thick[-2] / t2
        self.top_exp = math.exp(-self.top / self.hscale)
        self.top_hscale_rho0_cfac = self.rho0 * self.cfac * self.hscale

        # Splines in altitude: log(rho) and log(n-1) use all rows; log(thickness) ignores the top row.
        self.cs_log_rho = natural_spline(alt, log_rho)
        self.cs_log_n1 = natural_spline(alt, log_n1)
        thick_x = list(alt[: n - 1])
        thick_y = list(log_thick[: n - 1])
        if (
            n + 2 <= MAX_PROFILE
        ):  # init_fast_interpolation (atmo.c ~568-585): three extra points
            h12 = 0.5 * (h1 + h2)
            h14 = 0.25 * h1 + 0.75 * h2
            h18 = 0.125 * h1 + 0.875 * h2
            t12 = (
                self.hscale
                * self.cfac
                * self.rho0
                * (math.exp(-h12 / self.hscale) - self.top_exp)
            )
            t14 = (
                self.hscale
                * self.cfac
                * self.rho0
                * (math.exp(-h14 / self.hscale) - self.top_exp)
            )
            t18 = (
                self.hscale
                * self.cfac
                * self.rho0
                * (math.exp(-h18 / self.hscale) - self.top_exp)
            )
            thick_x += [h18, h14, h12]
            thick_y += [math.log(t18), math.log(t14), math.log(t12)]
        self.x_thick = np.array(thick_x)
        self.cs_log_thick = natural_spline(self.x_thick, np.array(thick_y))
        self.y_thick = np.array(thick_y)

        # Fast equidistant grid, atmo.c init_fast_interpolation.
        self.fac = (MAX_FAST_PROFILE - 1) / (self.top - self.bottom)
        g = np.arange(MAX_FAST_PROFILE) / self.fac + self.bottom
        g[-1] = self.top
        self.grid_alt = g
        below = g <= alt[n - 2]
        log_rho_g = np.empty(MAX_FAST_PROFILE)
        log_n1_g = np.empty(MAX_FAST_PROFILE)
        log_thick_g = np.empty(MAX_FAST_PROFILE)
        hb = g[below]
        log_rho_g[below] = spline_eval(alt, log_rho, self.cs_log_rho, hb)
        log_n1_g[below] = spline_eval(alt, log_n1, self.cs_log_n1, hb)
        log_thick_g[below] = spline_eval(
            self.x_thick, self.y_thick, self.cs_log_thick, hb
        )
        ht = g[~below]
        rho_t = self.cfac * self.rho0 * np.exp(-ht / self.hscale)
        thick_t = (
            self.hscale
            * self.cfac
            * self.rho0
            * (np.exp(-ht / self.hscale) - self.top_exp)
        )
        log_rho_g[~below] = np.log(rho_t)
        with np.errstate(divide="ignore", invalid="ignore"):
            lt = np.log(np.where(thick_t > 0.0, thick_t, 1.0))
        if np.any(
            thick_t <= 0.0
        ):  # only the last grid point (h = top): C7 extrapolates in log
            idx = np.nonzero(thick_t <= 0.0)[0]
            for i in idx:
                gi = np.nonzero(~below)[0][0] + i
                lt[i] = 2.0 * log_thick_g[gi - 1] - log_thick_g[gi - 2]
        log_thick_g[~below] = lt
        log_n1_g[~below] = np.log(ETADSN_CORSIKA * rho_t)
        self.fast_log_rho = log_rho_g
        self.fast_log_n1 = log_n1_g
        self.fast_log_thick = log_thick_g
        self.fast_rho = np.exp(log_rho_g)
        self.fast_n1 = np.exp(log_n1_g)
        self.fast_thick = np.exp(log_thick_g)
        self.fast_thick[-1] = self.fast_thick[-2] * (
            self.fast_thick[-2] / self.fast_thick[-3]
        )

        # init_refraction_tables (atmo.c 426-550): etadsn from the first row above obslev + 1.5 km.
        self.etadsn = ETADSN_CORSIKA
        above = np.nonzero(alt > self.obslev_cm + 1.5e5)[0]
        if above.size:
            k = int(above[0])
            self.etadsn = self.p_n1[k] / self.p_rho[k]
        self.obs_refidx = self.refidx_cm(self.obslev_cm)
        self.obs_thick = float(self.thickx_cm(self.obslev_cm))
        self._init_bending(alt, n1)

    # ---- index of refraction, density, thickness (cm)

    def refim1_cm(self, h) -> np.ndarray:
        """atmo.c refim1x_ (1513): n-1 at altitude h [cm], linear on the fast grid of n-1."""
        h = np.asarray(h, dtype=float)
        ii = np.floor(self.fac * (h - self.bottom)).astype(np.int64)
        ic = np.clip(ii, 0, MAX_FAST_PROFILE - 2)
        r = self.fac * (h - self.grid_alt[ic])
        out = r * (self.fast_n1[ic + 1] - self.fast_n1[ic]) + self.fast_n1[ic]
        out = np.where(h <= self.bottom, self.p_n1[0], out)
        out = np.where((h >= self.top) | (ii >= MAX_FAST_PROFILE - 1), 0.0, out)
        return out

    def refidx_cm(self, h) -> np.ndarray:
        """atmo.c refidx_ (1561): n = 1 + n-1."""
        return 1.0 + self.refim1_cm(h)

    def rhofx_cm(self, h) -> np.ndarray:
        """atmo.c rhofx_ (1393): density [g/cm^3], linear on the fast grid."""
        h = np.asarray(h, dtype=float)
        ii = np.floor(self.fac * (h - self.bottom)).astype(np.int64)
        ic = np.clip(ii, 0, MAX_FAST_PROFILE - 2)
        r = self.fac * (h - self.grid_alt[ic])
        out = r * (self.fast_rho[ic + 1] - self.fast_rho[ic]) + self.fast_rho[ic]
        out = np.where(ii >= MAX_FAST_PROFILE - 1, self.p_rho[-1], out)
        out = np.where(h <= self.bottom, self.p_rho[0], out)
        out = np.where(h > self.top + 0.001, 0.0, out)
        return out

    def thickx_cm(self, h) -> np.ndarray:
        """atmo.c thickx_ (1446): thickness [g/cm^2]. Top layer analytic, below linear on the grid."""
        h = np.asarray(h, dtype=float)
        ii = np.floor(self.fac * (h - self.bottom)).astype(np.int64)
        ic = np.clip(ii, 0, MAX_FAST_PROFILE - 2)
        r = self.fac * (h - self.grid_alt[ic])
        grid = r * (self.fast_thick[ic + 1] - self.fast_thick[ic]) + self.fast_thick[ic]
        grid = np.where(ii >= MAX_FAST_PROFILE - 1, 0.0, grid)
        grid = np.where(ii < 0, self.p_thick[0], grid)
        with np.errstate(over="ignore", invalid="ignore"):
            topl = self.top_hscale_rho0_cfac * (np.exp(-h / self.hscale) - self.top_exp)
        out = np.where(h > self.alt[self.n - 2], topl, grid)
        out = np.where(h <= self.bottom, self.p_thick[0], out)
        out = np.where(h >= self.top, 0.0, out)
        return out

    # ---- public metre interface

    def n1(self, h_m) -> np.ndarray:
        """n-1 at height h [m] above sea level (C7 refidx_ minus one)."""
        return self.refim1_cm(100.0 * np.asarray(h_m, dtype=float))

    def refidx(self, h_m) -> np.ndarray:
        return 1.0 + self.n1(h_m)

    def rho(self, h_m) -> np.ndarray:
        """Density [g/cm^3] from the fast grid (C7 rhofx_)."""
        return self.rhofx_cm(100.0 * np.asarray(h_m, dtype=float))

    def thickness(self, h_m) -> np.ndarray:
        """Vertical thickness X(h) [g/cm^2] from the table path (C7 thickx_)."""
        return self.thickx_cm(100.0 * np.asarray(h_m, dtype=float))

    def rho_spline(self, h_m) -> np.ndarray:
        """Density [g/cm^3] from the exact natural spline of log(rho) (no fast grid), for geometry tests."""
        h = 100.0 * np.asarray(h_m, dtype=float)
        return np.exp(spline_eval(self.alt, np.log(self.p_rho), self.cs_log_rho, h))

    def n1_spline(self, h_m) -> np.ndarray:
        """n-1 from the exact natural spline of log(n-1) (no fast grid); used by the ray tracer."""
        h = 100.0 * np.asarray(h_m, dtype=float)
        return np.exp(spline_eval(self.alt, np.log(self.p_n1), self.cs_log_n1, h))

    # ---- refraction (atmo.c init_refraction_tables and raybnd_)

    def _init_bending(self, alt: np.ndarray, n1_rows: np.ndarray) -> None:
        theta0 = math.radians(45.0)
        n = self.n
        refidx_rows = 1.0 + n1_rows
        n_sint0 = refidx_rows * math.sin(theta0)
        theta1 = np.arcsin(n_sint0 / self.obs_refidx)
        c = np.cos(theta0 + 0.28 * (theta1 - theta0))
        s = np.sin(theta0 + 0.28 * (theta1 - theta0))
        airmass = 1.0 / math.cos(theta0)
        dz = alt - self.obslev_cm
        de = self.etadsn * (self.thickx_cm(self.obslev_cm) - self.thickx_cm(alt))
        t0_vt = (dz + de) / VC_CM_NS
        t0_45 = t0_vt * airmass
        _, t_vt, _ = _trace_planar(
            alt, self.obslev_cm, 0.0, TRACE_STEP_CM, self.refidx_cm
        )
        x_45, t_45, _ = _trace_planar(
            alt, self.obslev_cm, theta0, TRACE_STEP_CM, self.refidx_cm
        )
        neg = alt < self.obslev_cm
        t_vt = np.where(neg, -t_vt, t_vt)
        t_45 = np.where(neg, -t_45, t_45)
        x_45 = np.where(neg, -x_45, x_45)
        time0 = t_vt - t0_vt
        hori = np.where(
            x_45 >= 0.0,
            np.sqrt(np.abs(x_45) * c**3 / s),
            -np.sqrt(np.abs(x_45) * c**3 / s),
        )
        dd = (t_45 - t0_45) - (t_vt - t0_vt)
        time_a = np.sqrt(np.abs(dd) * c**3 / s**2)
        # C7 stores the density-indexed coefficients in reversed (ascending density) order.
        hori_rev = hori[::-1].copy()
        time_a_rev = time_a[::-1].copy()
        self.rho_rev = self.p_rho[::-1].copy()
        self.cs_bend_hori = natural_spline(self.rho_rev, hori_rev)
        self.cs_bend_time_a = natural_spline(self.rho_rev, time_a_rev)
        self.cs_bend_time0 = natural_spline(alt, time0)
        self.bend_hori_rev = hori_rev
        self.bend_time_a_rev = time_a_rev
        self.bend_time0_rows = time0
        self.fast_rho_fac = (MAX_FAST_PROFILE - 1) / self.p_rho[0]
        rr = np.arange(MAX_FAST_PROFILE) / self.fast_rho_fac
        rr[-1] = self.p_rho[0]
        self.fast_rho_rev = rr
        self.fast_bend_hori = spline_eval(self.rho_rev, hori_rev, self.cs_bend_hori, rr)
        self.fast_bend_time_a = spline_eval(
            self.rho_rev, time_a_rev, self.cs_bend_time_a, rr
        )
        self.fast_bend_time0 = spline_eval(
            alt, time0, self.cs_bend_time0, self.grid_alt
        )
        del n

    def raybnd_cm(self, zem_cm: float, zenith: float) -> tuple[float, float, float]:
        """Port of atmo.c raybnd_ (1691) for a ray with direction (sin z, 0, cos z).

        Returns (dx [cm], dt [ns], observed zenith [rad]). dx is the horizontal displacement with
        respect to the straight line at the observation level (positive along the emission azimuth
        with u > 0), dt the travel time from emission to the observation level.
        Returns (nan, nan, nan) when the ray cannot reach the observation level (C7 returns unchanged).
        """
        u = math.sin(zenith)
        w = math.cos(zenith)
        airmass = abs(1.0 / w) if w != 0.0 else 99999.0
        dz = abs(zem_cm - self.obslev_cm)
        rho = float(self.rhofx_cm(zem_cm))
        de = self.etadsn * abs(self.obs_thick - float(self.thickx_cm(zem_cm)))
        ialt = int(self.fac * (zem_cm - self.bottom))
        irho = int(self.fast_rho_fac * rho)
        ialt = min(max(ialt, 0), MAX_FAST_PROFILE - 1)
        irho = min(
            max(irho, 0), MAX_FAST_PROFILE - 2
        )  # C7 reads one past the end at rho = rho_ground
        ralt = self.fac * (zem_cm - self.grid_alt[ialt])
        rrho = self.fast_rho_fac * (rho - self.fast_rho_rev[irho])
        sin_em = math.sqrt(u * u)
        if sin_em <= 0.0:
            dt = (dz + de) * airmass / VC_CM_NS + _rpol_linear(
                self.alt, self.bend_time0_rows, zem_cm
            )
            return 0.0, dt, 0.0
        if sin_em > 1.0:
            return float("nan"), float("nan"), float("nan")
        theta_em = math.asin(sin_em)
        sin_obs = sin_em * float(self.refidx_cm(zem_cm)) / self.obs_refidx
        if sin_obs > 1.0:
            return float("nan"), float("nan"), float("nan")
        theta_obs = math.asin(sin_obs)
        c = math.cos(theta_em + 0.28 * (theta_obs - theta_em))
        s = math.sin(theta_em + 0.28 * (theta_obs - theta_em))
        fh = self.fast_bend_hori
        ft = self.fast_bend_time_a
        h_ = rrho * (fh[irho + 1] - fh[irho]) + fh[irho]
        t_ = rrho * (ft[irho + 1] - ft[irho]) + ft[irho]
        t0 = (
            ralt * (self.fast_bend_time0[ialt + 1] - self.fast_bend_time0[ialt])
            + self.fast_bend_time0[ialt]
        )
        hori_off = -(h_ * h_) * s / (c**3)
        travel = t0 - (t_ * t_) * (s * s) / (c**3)
        travel += (dz + de) * airmass / VC_CM_NS
        # Displacement uses the updated direction u * sin_obs / sin_em, divided by sin_obs.
        u_new = u * sin_obs / sin_em
        dx = hori_off * u_new / sin_obs
        return dx, travel, theta_obs

    def raybnd(self, zem_m: float, zenith_rad: float) -> tuple[float, float, float]:
        """raybnd_ in metres and ns: (dx [m], dt [ns], observed zenith [rad])."""
        dx_cm, dt, zo = self.raybnd_cm(100.0 * float(zem_m), float(zenith_rad))
        return dx_cm / 100.0, dt, zo


# --------------------------------------------------------------------------- 5-layer fit


@dataclass(frozen=True)
class Fit5:
    """CORSIKA 5-layer EGS fit in CORSIKA units: heights [cm], a and b [g/cm^2], c [cm]."""

    lower_cm: np.ndarray  # lower boundary of layers 1..5
    top_cm: float
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray

    def thickness(self, h_m) -> np.ndarray:
        """X(h) [g/cm^2]; h in metres. Layer i is used for h < lower_{i+1} (atmo.c fn_thick, 2226)."""
        h = 100.0 * np.asarray(h_m, dtype=float)
        idx = np.clip(np.searchsorted(self.lower_cm, h, side="right") - 1, 0, 4)
        out = np.empty_like(h)
        m = idx < 4
        out[m] = self.a[idx[m]] + self.b[idx[m]] * np.exp(-h[m] / self.c[idx[m]])
        out[~m] = self.a[4] - self.b[4] * h[~m] / self.c[4]
        return np.where(h > self.top_cm, 0.0, out)

    def rho(self, h_m) -> np.ndarray:
        """rho(h) = -dX/dh [g/cm^3] (atmo.c fn_rhof, 2241)."""
        h = 100.0 * np.asarray(h_m, dtype=float)
        idx = np.clip(np.searchsorted(self.lower_cm, h, side="right") - 1, 0, 4)
        out = np.empty_like(h)
        m = idx < 4
        out[m] = self.b[idx[m]] / self.c[idx[m]] * np.exp(-h[m] / self.c[idx[m]])
        out[~m] = self.b[4] / self.c[4]
        return np.where(h > self.top_cm, 0.0, out)


_FIT_LINE = re.compile(
    r"Layer\s+(\d+):\s+([-\d.]+)\s*km\s*<\s*h\s*<\s*([-\d.]+)\s*km:\s*a\s*=\s*([-\d.eE+]+),\s*b\s*=\s*([-\d.eE+]+),\s*c\s*=\s*([-\d.eE+]+)"
)


def parse_fit5_log(path: str | Path) -> Fit5:
    """Parse the 5-layer fit printed by a CORSIKA7 run with ATMOSPHERE 99 (atmo.c:2598-2601).

    Reads the first block that starts with 'Results of the atmosphere fit:' and has five layer lines.
    Heights in the log are km, c is in cm, a and b are in g/cm^2 (as in atmo.c).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    start = text.find("Results of the atmosphere fit:")
    if start < 0:
        raise ValueError(f"{path}: no 'Results of the atmosphere fit' block")
    block = text[start:].splitlines()[1:]
    layers = []
    for line in block:
        m = _FIT_LINE.search(line)
        if m:
            layers.append(m.groups())
        elif layers:
            break
    if len(layers) != 5:
        raise ValueError(f"{path}: expected 5 fit layers, found {len(layers)}")
    idx = [int(g[0]) for g in layers]
    if idx != [1, 2, 3, 4, 5]:
        raise ValueError(f"{path}: unexpected layer numbering {idx}")
    lower = np.array([float(g[1]) for g in layers]) * 1e5
    upper = np.array([float(g[2]) for g in layers]) * 1e5
    if np.any(np.abs(upper[:-1] - lower[1:]) > 1e-6 * 1e5):
        raise ValueError(f"{path}: layer boundaries are not contiguous")
    a = np.array([float(g[3]) for g in layers])
    b = np.array([float(g[4]) for g in layers])
    c = np.array([float(g[5]) for g in layers])
    return Fit5(lower_cm=lower, top_cm=float(upper[-1]), a=a, b=b, c=c)


# --------------------------------------------------------------------------- independent ray tracer


def snell_trace(
    n1_func, emission_m, zenith_rad, obslev_m: float, step_m: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Fine-step Snell ray tracer in a plane-parallel atmosphere.

    The ray keeps p = n sin(theta) = n(z_e) sin(theta_e) (theta from the vertical, downward ray).
    Integrating over depth d = z_e - z:
        dX/dd = tan(theta(z))                       horizontal displacement
        dT/dd = n(z) / (c cos(theta(z)))            travel time, c = 0.299792458 m/ns
    with composite Simpson's rule on N = ceil(D / step_m) steps per ray (N even; D = z_e - z_o).
    Returns (dx [m], dt [ns]) where dx = X - h tan(theta_e) is the displacement relative to the
    straight line at the observation level and dt the travel time from emission to observation.
    Vectorised over arrays of emission heights [m] and zeniths [rad] (same shape).
    """
    ze = np.atleast_1d(np.asarray(emission_m, dtype=float))
    th_e = np.broadcast_to(np.atleast_1d(np.asarray(zenith_rad, dtype=float)), ze.shape)
    depth = ze - obslev_m
    if np.any(depth <= 0):
        raise ValueError("emission heights must lie above the observation level")
    n_steps = math.ceil(float(np.max(depth)) / step_m)
    n_steps += n_steps % 2  # Simpson needs an even number of intervals
    dd = depth / n_steps
    n_e = 1.0 + n1_func(ze)
    p = n_e * np.sin(th_e)

    def integrands(z):
        n = 1.0 + n1_func(z)
        s = p / n
        co = np.sqrt(1.0 - s * s)
        return s / co, n / (VC_M_NS * co)

    X = np.zeros(ze.shape)
    T = np.zeros(ze.shape)
    for k in range(n_steps):
        z0 = ze - k * dd
        z1 = ze - (k + 0.5) * dd
        z2 = ze - (k + 1.0) * dd
        f0x, f0t = integrands(z0)
        f1x, f1t = integrands(z1)
        f2x, f2t = integrands(z2)
        X += dd / 6.0 * (f0x + 4.0 * f1x + f2x)
        T += dd / 6.0 * (f0t + 4.0 * f1t + f2t)
    dx = X - ze * 0.0 - (ze - obslev_m) * np.tan(th_e)
    return dx, T


# --------------------------------------------------------------------------- slant depths


def vertical_depth(rho_func, h_m: float, top_m: float, step_m: float = 1.0) -> float:
    """X_v(h): integral of rho dz from h to the top [g/cm^2] (rho in g/cm^3, step in m, result x100)."""
    z = np.arange(h_m, top_m + 0.5 * step_m, step_m)
    r = rho_func(z)
    return float(np.trapezoid(r, z) * 100.0)


def slant_planar(vertical_depth_value: float, zenith_rad: float) -> float:
    """Flat-atmosphere slant depth X_v / cos(theta) (C7 flat geometry below 65 deg)."""
    return vertical_depth_value / math.cos(zenith_rad)


def slant_spherical(
    rho_func,
    h_m: float,
    zenith_rad: float,
    top_m: float,
    radius_m: float = EARTH_RADIUS_M,
    n_points: int = 40001,
) -> float:
    """Spherical slant depth [g/cm^2]: integral of rho along an up-going ray from altitude h_m.

    Path parameter s from the emission point; r(s)^2 = r0^2 + s^2 + 2 r0 s cos(zenith),
    r0 = R + h, altitude = r - R, integration until the altitude reaches top_m.
    """
    r0 = radius_m + h_m
    rt = radius_m + top_m
    c = math.cos(zenith_rad)
    s_max = -r0 * c + math.sqrt(rt * rt - r0 * r0 * (1.0 - c * c))
    s = np.linspace(0.0, s_max, n_points)
    r = np.sqrt(r0 * r0 + s * s + 2.0 * r0 * s * c)
    rho = rho_func(r - radius_m)
    return float(np.trapezoid(rho, s) * 100.0)


# --------------------------------------------------------------------------- table density and overburden


def table_density_c8(profile: AtmProfile, h_m) -> np.ndarray:
    """Table density [g/cm^3] as C8 interpolates it (FlatInterpolatedMedium, AtmosphereTable.inl).

    C8 builds a lookup table with log10(rho) linear in log10(R_E + h) between the table rows and
    constant outside the table. Here: np.interp of the same quantities. Exact at the rows.
    """
    h = np.asarray(h_m, dtype=float)
    rows_r = np.log10(EARTH_RADIUS_M + 1000.0 * profile.alt_km)
    log_r = np.log10(EARTH_RADIUS_M + h)
    return 10.0 ** np.interp(log_r, rows_r, np.log10(profile.rho))


def table_grid_c8(profile: AtmProfile, step_m: float = 1.0):
    """Overburden X(h) = integral of table_density_c8 from h to the top row [g/cm^2] on a grid.

    Returns (z_m, rho_gcm3, x_gcm2) on z = 0 .. top with step step_m (trapezoid rule, as the C8
    test driver integrates its own density). x is zero at the top row.
    """
    top_m = 1000.0 * float(profile.alt_km[-1])
    z = np.arange(0.0, top_m + 0.5 * step_m, step_m)
    rho = table_density_c8(profile, z)
    x = np.zeros_like(z)
    x[:-1] = np.cumsum((0.5 * (rho[1:] + rho[:-1]) * step_m * 100.0)[::-1])[::-1]
    return z, rho, x


def table_grid_spline(profile: AtmProfile, step_m: float = 1.0):
    """As table_grid_c8, with the density from the natural spline of log(rho) through the rows.

    This is the interpolation that reproduces the thickness column of the North and South tables
    (see the table note); it is reported next to the C8 scheme, not used by C8.
    """
    alt_cm = 1.0e5 * profile.alt_km
    log_rho = np.log(profile.rho)
    coef = natural_spline(alt_cm, log_rho)
    top_m = 1000.0 * float(profile.alt_km[-1])
    z = np.arange(0.0, top_m + 0.5 * step_m, step_m)
    rho = np.exp(spline_eval(alt_cm, log_rho, coef, 100.0 * z))
    x = np.zeros_like(z)
    x[:-1] = np.cumsum((0.5 * (rho[1:] + rho[:-1]) * step_m * 100.0)[::-1])[::-1]
    return z, rho, x
