"""Readers for CORSIKA7 IACT (eventio) and CORSIKA8 Cherenkov (Parquet) output.

Both readers return the same structures (``ShowerLight``, ``ReuseLight``, ``Bunches``)
in the validation frame, which is the CORSIKA7 frame: x north, y west, z up, origin at
the shower core on the observation level. Units: m, ns, photons.

Frame mapping (CORSIKA8 -> validation frame), evidence in ../corsika8-gm:

* Root coordinate system: Cartesian, origin at the Earth centre, z radial
  (applications/c8_air_shower.cpp:558-560). The core is at (0, 0, R + h_obs)
  (c8_air_shower.cpp:687), so x, y are horizontal offsets from the core, z the radial
  height. Heights are converted to the validation frame by subtracting R + h_obs.
* Shower direction (propagation): a = (sin(th) cos(ph), sin(th) sin(ph), -cos(th))
  (c8_air_shower.cpp:676); the injection point lies at core - a * t (c8_air_shower.cpp:688).
  ``shower_direction`` below uses the same expression for both codes.
* Observer position: Point(rootCS, obsX, obsY, h_obs + obsZ) with obsX -> x, obsY -> y
  (c8_air_shower.cpp:1031-1032, options at 373-388). config.yaml records the base
  positions (Cherenkov.inl:791-794, position = getPosition() at start, no offset).
* Core offsets: each use of the array shifts the observer centre by (xOffset, yOffset)
  (Cherenkov.inl:521-533; LightObserver.inl:30-35, centre = base + offset). The offsets are
  written to array_offsets.parquet (Cherenkov.inl:732-738). A telescope of use u is therefore
  at ``base + offset_u`` in the core frame.
* Hit positions: hitX/hitY are relative to the *shifted* observer centre
  (SphericalObserver.inl:42-45), so the absolute photon position is base + offset + hit.
  hitZ is not written; the photon position is taken on the plane through the sphere
  centre, z = telescope height (same convention as CORSIKA7, see below).
* Emission altitude: |emission point| - R_mean (SphericalObserver.inl:32-34, R_mean =
  6371 km, PhysicalConstants.hpp:73), i.e. altitude above sea level.
* Time: photon time minus |core - injection| / c (c8_air_shower.cpp:1069,
  Cherenkov.inl:398). Field name ``time`` in light.parquet, ns.
* Shower index: the Parquet streamer adds a ``shower`` column to every table
  (corsika/detail/output/ParquetStreamer.inl:24); light.parquet and array_offsets.parquet
  both carry it. Observer id obsId = use * n_tel + telescope (Cherenkov.inl:664, 1033).
* Magnetic field: 50 uT along root +x (c8_air_shower.cpp:608), the same as the CORSIKA7
  card ``MAGNET 50.0 0.0`` with x north (run-c7.sh). The muon impact point at ground lies at
  +y in both codes for the same charge (level2-results.md, single muons), and the
  arrival time of gamma light increases with x for both codes at zenith 20 deg.

Mapping used: identity for x, y and for the direction components. This is a convention
check, not a proof. TODO: verify the sign of the azimuth (phi != 0) for both codes with a
run at azimuth 90 deg (C7 PHIP vs C8 -a); see ``c8_to_validation_xy``.

CORSIKA7 (IACT eventio) conventions, evidence in ../corsika7/bernlohr/iact.c:
* Bunch positions are relative to the telescope centre, shifted by the array offset:
  ``bunch->x = x - sx*z0 - x0`` (iact.c:3355) with ``x0 += xoff`` (iact.c:4753), and the
  sphere/plane height z0 is the telescope centre height.
* Array offset ``xoffset`` is written to the file (iact.c:4739, tag 1203). eventio reports
  ``impact_x = -array_offset_x`` (eventio iact IACTFile.__iter__), so the array offset is
  ``-impact_x``.
* Times are relative to ``toffset`` (level2-results.md, time zero), zem is height a.s.l.
  Photon bunch x, y, zem, time are in cm, ns, cm, ns; the reuse weight is the sampling area
  (iact.c:4605-4607, 4745), assumed to be in cm^2 (TODO verify).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

C_LIGHT_M_PER_NS = 0.299792458
EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Telescope:
    """Telescope (sphere) of the array, configured position, validation frame, m."""

    index: int
    x_m: float
    y_m: float
    z_m: float
    r_m: float


@dataclass
class Bunches:
    """Photon bunches of one telescope and one reuse.

    ``x_m, y_m`` are absolute positions in the validation frame on the plane through the
    telescope centre at height ``plane_z_m`` (telescope centre plus array offset plus the
    bunch position relative to the centre). ``cx, cy`` are direction cosines, ``t_ns`` the
    arrival time as written by the code (see summary.py for the time convention),
    ``zem_m`` the emission altitude a.s.l., ``photons`` the photon count (weight).
    """

    x_m: np.ndarray
    y_m: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    t_ns: np.ndarray
    zem_m: np.ndarray
    photons: np.ndarray
    plane_z_m: float = 0.0

    def __len__(self) -> int:
        return int(self.photons.shape[0])

    @classmethod
    def empty(cls, plane_z_m: float = 0.0) -> Bunches:
        z = np.zeros(0, dtype=np.float64)
        return cls(
            z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), plane_z_m
        )


@dataclass
class ReuseLight:
    """One use of the array within a shower (one core position).

    ``offset_x_m, offset_y_m``: array offset, telescopes are at configured position plus
    offset in the core frame (the core is at the origin). ``area_weight``: sampling area of
    the core position [m^2] (NaN if not recorded, 0 for C8 without core scattering).
    ``bunches``: telescope index -> Bunches (telescopes without light are absent).
    """

    reuse_id: int
    offset_x_m: float
    offset_y_m: float
    area_weight: float
    bunches: dict[int, Bunches] = field(default_factory=dict)


@dataclass
class ShowerLight:
    """All light of one shower: header values and one ``ReuseLight`` per use."""

    code: str
    shower_index: int
    reuses: list[ReuseLight]
    header: dict[str, Any] = field(default_factory=dict)


def shower_direction(zenith_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit propagation direction of the shower in the validation frame.

    Same expression as CORSIKA8 (c8_air_shower.cpp:676); CORSIKA7 PHIP is assumed to give
    the same sign for the azimuth (checked for phi = 0 only, see module docstring).
    """
    th = math.radians(zenith_deg)
    ph = math.radians(azimuth_deg)
    return np.array(
        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)],
        dtype=np.float64,
    )


def c8_to_validation_xy(x_m, y_m):
    """Map CORSIKA8 root-frame horizontal positions (scalars or arrays) to the validation frame.

    TODO: identity mapping is assumed (see module docstring for the evidence). If the
    azimuth test (phi != 0) shows a sign flip in y, change it here only.
    """
    if np.ndim(x_m) == 0 and np.ndim(y_m) == 0:
        return float(x_m), float(y_m)
    return np.asarray(x_m, dtype=np.float64), np.asarray(y_m, dtype=np.float64)


# ---------------------------------------------------------------------------
# CORSIKA7 (eventio IACT)
# ---------------------------------------------------------------------------


def c7_array_offset_m(impact_cm: float) -> float:
    """Array offset [m] from the eventio ``impact_x``/``impact_y`` value [cm].

    eventio sets impact = -array_offset (eventio iact IACTFile.__iter__).
    """
    return -float(impact_cm) / 100.0


def c7_bunches(
    raw: Any, telescope: Telescope, offset_x_m: float, offset_y_m: float
) -> Bunches:
    """Convert eventio photon bunches of one telescope to validation-frame ``Bunches``.

    ``raw`` is a structured array with fields x, y (cm, relative to the shifted telescope
    centre), cx, cy, time (ns), zem (cm a.s.l.), photons.
    """
    if raw is None or len(raw) == 0:
        return Bunches.empty(plane_z_m=telescope.z_m)
    photons = np.asarray(raw["photons"], dtype=np.float64)
    return Bunches(
        x_m=telescope.x_m + offset_x_m + np.asarray(raw["x"], dtype=np.float64) / 100.0,
        y_m=telescope.y_m + offset_y_m + np.asarray(raw["y"], dtype=np.float64) / 100.0,
        cx=np.asarray(raw["cx"], dtype=np.float64),
        cy=np.asarray(raw["cy"], dtype=np.float64),
        t_ns=np.asarray(raw["time"], dtype=np.float64),
        zem_m=np.asarray(raw["zem"], dtype=np.float64) / 100.0,
        photons=photons,
        plane_z_m=telescope.z_m,
    )


def _header_value(header: Any, name: str, default: float = float("nan")) -> float:
    try:
        return float(header[name])
    except KeyError, ValueError, TypeError, IndexError:
        return default


def c7_header_info(header: Any) -> dict[str, float]:
    """Zenith and azimuth [deg], total energy [GeV] from a CORSIKA7 event header."""
    zen = _header_value(header, "zenith")
    azi = _header_value(header, "azimuth")
    return {
        "zenith_deg": math.degrees(zen) if math.isfinite(zen) else float("nan"),
        "azimuth_deg": math.degrees(azi) if math.isfinite(azi) else float("nan"),
        "energy_gev": _header_value(header, "total_energy"),
        "first_interaction_height_m": _header_value(header, "first_interaction_height")
        / 100.0,
        "run_number": _header_value(header, "run_number"),
    }


def iter_c7_showers(
    events: Iterable[Any], telescopes: tuple[Telescope, ...]
) -> Iterator[ShowerLight]:
    """Group consecutive eventio ``Event`` objects into showers.

    eventio yields one ``Event`` per reuse; reuses of one shower share ``event_number``.
    Shower indices count from 0 in file order. Works on any objects with the attributes
    ``event_number, reuse (1-based), impact_x, impact_y, photon_bunches, header,
    reuse_weight``.
    """
    current_key: Any = object()
    group: list[Any] = []
    index = -1
    for ev in events:
        key = ev.event_number
        if key != current_key and group:
            index += 1
            yield _c7_shower(group, telescopes, index)
            group = []
        current_key = key
        group.append(ev)
    if group:
        index += 1
        yield _c7_shower(group, telescopes, index)


def _c7_shower(
    group: list[Any], telescopes: tuple[Telescope, ...], index: int
) -> ShowerLight:
    reuses = []
    for ev in group:
        off_x = c7_array_offset_m(ev.impact_x)
        off_y = c7_array_offset_m(ev.impact_y)
        bunches = {}
        for tel_index, raw in dict(ev.photon_bunches).items():
            tel = telescopes[int(tel_index)]
            bunches[int(tel_index)] = c7_bunches(raw, tel, off_x, off_y)
        # eventio reuse_weight is the sampling area of the core position (cm^2, TODO verify)
        area_m2 = float(ev.reuse_weight) * 1.0e-4
        reuses.append(
            ReuseLight(
                reuse_id=int(ev.reuse) - 1,
                offset_x_m=off_x,
                offset_y_m=off_y,
                area_weight=area_m2,
                bunches=bunches,
            )
        )
    return ShowerLight(
        code="c7",
        shower_index=index,
        reuses=reuses,
        header=c7_header_info(group[0].header),
    )


class C7Run:
    """One CORSIKA7 IACT eventio file (the output of one block)."""

    def __init__(self, path: str | Path):
        from eventio.iact import IACTFile

        self.path = Path(path)
        self._file = IACTFile(str(self.path))
        tel = self._file.telescope_positions
        xs = np.asarray(tel["x"], dtype=np.float64) / 100.0
        ys = np.asarray(tel["y"], dtype=np.float64) / 100.0
        zs = np.asarray(tel["z"], dtype=np.float64) / 100.0
        rs = np.asarray(tel["r"], dtype=np.float64) / 100.0
        self.telescopes: tuple[Telescope, ...] = tuple(
            Telescope(i, float(xs[i]), float(ys[i]), float(zs[i]), float(rs[i]))
            for i in range(len(xs))
        )

    def iter_showers(self) -> Iterator[ShowerLight]:
        yield from iter_c7_showers(self._file, self.telescopes)


# ---------------------------------------------------------------------------
# CORSIKA8 (Parquet)
# ---------------------------------------------------------------------------


def c8_telescopes(
    config: Mapping[str, Any], z_m: float | Iterable[float]
) -> tuple[Telescope, ...]:
    """Telescopes of one array use from the Cherenkov config.yaml.

    Observer ids are 0..n_tel-1 for use 0. Positions are the configured (base) positions.
    The height is not in config.yaml as a height above the core (it is stored as an
    absolute radius); pass the configured observer height ``z_m`` (scalar or one per
    observer), e.g. ``telescopes.z_m`` of the case.
    """
    obs = config.get("observers") or {}
    n_tel = int(config.get("n_tel", len(obs)))
    by_id: dict[int, Mapping[str, Any]] = {int(o["id"]): o for o in obs.values()}
    if np.ndim(z_m) == 0:
        zs = [float(z_m)] * n_tel
    else:
        zs = [float(z) for z in z_m]
    tels = []
    for i in range(n_tel):
        o = by_id[i]
        pos = o["position"]
        tels.append(
            Telescope(
                index=i,
                x_m=float(pos[0]),
                y_m=float(pos[1]),
                z_m=zs[i],
                r_m=float(o.get("radius", 12.5)),
            )
        )
    return tuple(tels)


def c8_light_batches(
    path: str | Path, batch_size: int = 100_000
) -> Iterator[dict[str, np.ndarray]]:
    """Stream light.parquet in record batches as dicts of numpy arrays (no full load)."""
    import pyarrow.parquet as pq

    cols = [
        "shower",
        "obsId",
        "hitX",
        "hitY",
        "dirX",
        "dirY",
        "emissionAlt",
        "time",
        "weight",
    ]
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        yield {name: batch.column(name).to_numpy(zero_copy_only=False) for name in cols}


def c8_offsets_table(
    path: str | Path,
) -> dict[int, dict[int, tuple[float, float, float]]]:
    """array_offsets.parquet -> {shower: {useId: (xOffset, yOffset, areaWeight)}}."""
    import pyarrow.parquet as pq

    t = pq.read_table(str(path)).to_pydict()
    out: dict[int, dict[int, tuple[float, float, float]]] = {}
    for s, u, x, y, a in zip(
        t["shower"], t["useId"], t["xOffset"], t["yOffset"], t["areaWeight"]
    ):
        out.setdefault(int(s), {})[int(u)] = (float(x), float(y), float(a))
    return out


def iter_c8_showers(
    batches: Iterable[Mapping[str, np.ndarray]],
    offsets: Mapping[int, Mapping[int, tuple[float, float, float]]],
    telescopes: tuple[Telescope, ...],
    n_use: int,
    n_tel: int,
    n_showers: int | None = None,
) -> Iterator[ShowerLight]:
    """Group streamed light rows into showers (rows of one shower are contiguous).

    With ``n_showers``, showers 0..n_showers-1 without any light row (no photon on any
    observer) are yielded as empty showers, in index order.

    Telescope of an observer id: ``obsId % n_tel``; use: ``obsId // n_tel``. The photon
    position is ``base + offset_use + hit`` (see module docstring); the time is written
    relative to the time offset already.
    """
    current: int | None = None
    parts: list[dict[str, np.ndarray]] = []
    seen: set[int] = set()

    def flush(shower: int) -> ShowerLight:
        return _c8_shower(
            shower, parts, offsets.get(shower, {}), telescopes, n_use, n_tel
        )

    next_index = 0

    def empty_until(stop: int) -> Iterator[ShowerLight]:
        nonlocal next_index
        while next_index < stop:
            yield _c8_shower(
                next_index, [], offsets.get(next_index, {}), telescopes, n_use, n_tel
            )
            next_index += 1

    for batch in batches:
        shower = np.asarray(batch["shower"]).astype(np.int64)
        if shower.size == 0:
            continue
        # split the batch at shower boundaries
        bounds = np.flatnonzero(np.diff(shower)) + 1
        starts = np.concatenate(([0], bounds))
        stops = np.concatenate((bounds, [shower.size]))
        for a, b in zip(starts, stops):
            s = int(shower[a])
            if s != current:
                if current is not None:
                    yield flush(current)
                    parts = []
                    next_index = max(next_index, current + 1)
                if n_showers is not None:
                    yield from empty_until(s)
                if s in seen:
                    raise ValueError(
                        f"light.parquet rows of shower {s} are not contiguous"
                    )
                seen.add(s)
                current = s
                parts = []
            parts.append({k: np.asarray(v[a:b]) for k, v in batch.items()})
    if current is not None:
        yield flush(current)
        next_index = max(next_index, current + 1)
    if n_showers is not None:
        yield from empty_until(n_showers)


def _c8_shower(
    shower: int,
    parts: list[dict[str, np.ndarray]],
    shower_offsets: Mapping[int, tuple[float, float, float]],
    telescopes: tuple[Telescope, ...],
    n_use: int,
    n_tel: int,
) -> ShowerLight:
    reuses = []
    for use in range(n_use):
        ox, oy, aw = shower_offsets.get(use, (0.0, 0.0, float("nan")))
        reuses.append(
            ReuseLight(reuse_id=use, offset_x_m=ox, offset_y_m=oy, area_weight=aw)
        )
    if parts:
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        obs = cat["obsId"].astype(np.int64)
        for oid in np.unique(obs):
            m = obs == oid
            use, tel_index = int(oid) // n_tel, int(oid) % n_tel
            tel = telescopes[tel_index]
            reuse = reuses[use]
            ox, oy = reuse.offset_x_m, reuse.offset_y_m
            hx = cat["hitX"][m].astype(np.float64)
            hy = cat["hitY"][m].astype(np.float64)
            x_abs, y_abs = c8_to_validation_xy(tel.x_m + ox + hx, tel.y_m + oy + hy)
            reuse.bunches[tel_index] = Bunches(
                x_m=x_abs,
                y_m=y_abs,
                cx=cat["dirX"][m].astype(np.float64),
                cy=cat["dirY"][m].astype(np.float64),
                t_ns=cat["time"][m].astype(np.float64),
                zem_m=cat["emissionAlt"][m].astype(np.float64),
                photons=cat["weight"][m].astype(np.float64),
                plane_z_m=tel.z_m,
            )
    return ShowerLight(code="c8", shower_index=shower, reuses=reuses)


class C8Run:
    """One CORSIKA8 Cherenkov output directory (light.parquet, array_offsets.parquet, config.yaml)."""

    def __init__(self, cherenkov_dir: str | Path, z_m: float | Iterable[float]):
        import yaml

        self.dir = Path(cherenkov_dir)
        with open(self.dir / "config.yaml") as fh:
            self.config = yaml.safe_load(fh)
        self.telescopes = c8_telescopes(self.config, z_m)
        self.n_tel = int(self.config.get("n_tel", len(self.telescopes)))
        self.n_use = int(self.config.get("n_use", 1))
        self.offsets_path = self.dir / "array_offsets.parquet"

    def iter_showers(
        self, batch_size: int = 100_000, n_showers: int | None = None
    ) -> Iterator[ShowerLight]:
        offsets = (
            c8_offsets_table(self.offsets_path) if self.offsets_path.exists() else {}
        )
        yield from iter_c8_showers(
            c8_light_batches(self.dir / "light.parquet", batch_size),
            offsets,
            self.telescopes,
            self.n_use,
            self.n_tel,
            n_showers,
        )
