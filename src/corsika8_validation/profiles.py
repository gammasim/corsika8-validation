"""Longitudinal profiles: shower maximum (Xmax) and particle number at maximum (Nmax).

Port of project-notes/.../scripts/level2/xmax.py.

* CORSIKA7: ``LONGI T 10. F T`` blocks in the ``.long`` file, depth = vertical slant
  column X [g/cm^2] from the top of the atmosphere, column 8 = charged particles. The
  slant depth from the first interaction is ``(X - T_first) / cos(theta)`` where
  ``T_first`` is the vertical thickness at the first-interaction height.
* CORSIKA8: ``profile/profile.parquet`` (LongitudinalWriter, columns ``shower``, the depth
  column, ``charged``). Its depth is already the slant depth from the injection point,
  which is the first interaction for forced interactions.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def read_atmprof(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Altitude [km] and vertical thickness [g/cm^2] columns of a CORSIKA atmprof file."""
    alt, thick = [], []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 3:
            continue
        try:
            alt.append(float(p[0]))
            thick.append(float(p[2]))
        except ValueError:
            continue
    if len(alt) < 2:
        raise ValueError(f"no atmosphere table in {path}")
    return np.array(alt), np.array(thick)


def atmosphere_thickness_gcm2(path: str | Path, height_m: float) -> float:
    """Vertical thickness at a height [m] a.s.l., log-linear interpolation of the table."""
    alt, thick = read_atmprof(path)
    h = height_m / 1000.0
    if h < alt[0] or h > alt[-1]:
        raise ValueError(f"height {height_m} m outside the atmosphere table")
    return float(np.exp(np.interp(h, alt, np.log(thick))))


def peak_position(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Position and value of the maximum; parabola through the maximum and its neighbours."""
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        y0, y1, y2 = y[i - 1], y[i], y[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            return float(x[i] + 0.5 * (y0 - y2) / den * (x[1] - x[0])), float(y1)
    return float(x[i]), float(y[i])


def c7_long_profiles(path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per-shower (X [g/cm^2 vertical], charged) arrays from a CORSIKA7 .long file, in order."""
    lines = Path(path).read_text().splitlines()
    out = []
    for k, line in enumerate(lines):
        if "LONGITUDINAL DISTRIBUTION IN" in line and "ENERGY" not in line:
            xs, ch = [], []
            for r in lines[k + 2 :]:
                p = r.split()
                if len(p) < 8 or not p[0][0].isdigit():
                    break
                xs.append(float(p[0]))
                ch.append(float(p[7]))
            if xs:
                out.append((np.array(xs), np.array(ch)))
    return out


def c7_xmax_nmax(
    long_path: str | Path, zenith_deg: float, t_first_gcm2: float
) -> list[tuple[float, float]]:
    """(Xmax slant from first interaction [g/cm^2], Nmax) per shower of a CORSIKA7 .long file."""
    cz = math.cos(math.radians(zenith_deg))
    res = []
    for x, y in c7_long_profiles(long_path):
        xs = (x - t_first_gcm2) / cz
        res.append(peak_position(xs, y))
    return res


C8_DEPTH_COLUMNS = ("X", "grammage")


def c8_profile_columns(column_names: list[str]) -> tuple[str, str]:
    """(depth column, charged column) of a C8 longitudinal profile table; ValueError if unknown."""
    depth = None
    for c in column_names:
        if c == "X" or "grammage" in c.lower():
            depth = c
            break
    if depth is None:
        raise ValueError(f"no depth column in C8 profile columns {column_names}")
    if "charged" not in column_names:
        raise ValueError(f"no 'charged' column in C8 profile columns {column_names}")
    return depth, "charged"


def c8_xmax_nmax(profile_path: str | Path) -> dict[int, tuple[float, float]]:
    """{shower index: (Xmax slant from injection [g/cm^2], Nmax)} from profile.parquet."""
    import pyarrow.parquet as pq

    names = pq.read_schema(str(profile_path)).names
    depth, charged = c8_profile_columns(names)
    t = pq.read_table(str(profile_path), columns=["shower", depth, charged]).to_pydict()
    shower = np.asarray(t["shower"], dtype=np.int64)
    depth_v = np.asarray(t[depth], dtype=np.float64)
    charged_v = np.asarray(t[charged], dtype=np.float64)
    out: dict[int, tuple[float, float]] = {}
    for s in np.unique(shower):
        m = shower == s
        order = np.argsort(depth_v[m])
        out[int(s)] = peak_position(depth_v[m][order], charged_v[m][order])
    return out
