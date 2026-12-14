"""Stage 3 site inputs: resolve C7 site and array settings from the model repository and match
them to what CORSIKA8 (C8) can express.

The resolver reads the model JSON and ECSV files directly (no simtools, no database). Rules are
those of simtools ``corsika/corsika_config.py`` (``get_site_config_parameters``,
``get_corsika_telescope_list``, ``_to_corsika_phi``, ``_get_starting_grammage_value``) and of the
CORSIKA7 manual:

- ``MAGNET BX BZ``: BX horizontal (magnetic north, along C7 x), BZ vertical, positive downwards.
- ``ARRANG``: angle between array x and magnetic north, positive if x points West.
- ``ECUTS``: hadrons, muons, electrons, photons (GeV).
- ``OBSLEV`` in cm, ``TELESCOPE x y z r`` in cm with the sphere centre at (x, y, z).

Pure conversions (depth to height, time shift, azimuth) are at module level; the file access is
in :func:`resolve`. :func:`match` maps the resolved values to C7 card lines and C8 arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SCHEMA = "c8val-resolved-inputs"
SCHEMA_VERSION = 1
DEFAULT_MODEL_VERSION = "8.0.0"
SITES = {"North": "OBS-North", "South": "OBS-South"}
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_BLOCKED = 3

#: C7 time reference altitude of the IACT output (toffset assumes 120 km) [m].
C7_TIME_REFERENCE_ALTITUDE_M = 120_000.0
#: Speed of light [m/ns].
C_M_PER_NS = 0.299792458
#: Item keys that match/override; order is the order of the match output.
SITE_ITEMS = (
    "magnet",
    "arrang",
    "obslev",
    "atmosphere",
    "telescopes",
    "ecuts",
    "cwavlg",
    "cersiz",
    "max_bunches",
)
RUN_ITEMS = ("erange", "viewcone", "cscat", "hadronic", "phip")
ITEM_KEYS = SITE_ITEMS + RUN_ITEMS
#: C8 hadronic models accepted by this resolver (``-M`` in c8_air_shower.cpp).
C8_HADRONIC_MODELS = ("EPOS-LHC-R",)

STATUS_MATCHED = "matched"
STATUS_UNMATCHED = "unmatched"
STATUS_OVERRIDDEN = "overridden"


class SiteInputError(ValueError):
    """Missing or inconsistent model input (a configuration error, exit code 2)."""


# ----------------------------------------------------------------------------------------------
# Pure conversions
# ----------------------------------------------------------------------------------------------

#: 5-layer atmosphere fit of CORSIKA7 for atmprof1 (gen_atmprof_fit5.py, FITTED ATMOSPHERIC
#: PARAMETERS of the log of ATMOSPHERE 99 Y, atmprof1). Heights in cm, thickness in g/cm2.
_FIT5_HLAY_CM = (0.0, 1.0e6, 1.9e6, 4.25e6, 10.5e6)
_FIT5_AATM = (
    -135.70362649423487,
    -21.475758511741901,
    0.58739186336366345,
    -5.7716958726095058e-04,
    9.5744001493598934e-04,
)
_FIT5_BATM = (
    1174.0036264942348,
    1265.4464073466547,
    1350.3280564946865,
    560.65071282400993,
    1.0,
)
_FIT5_CATM = (
    994186.38,
    719349.44109273027,
    636143.04000000004,
    772170.16000000003,
    12533422264.372639,
)
_FIT5_TOP_M = 120_000.0


def fit5_thickness_gcm2(height_m):
    """Vertical atmospheric depth above a height from the atmprof1 5-layer fit [g/cm2].

    Parameters
    ----------
    height_m : float
        Height above sea level [m].

    Returns
    -------
    float
        Thickness of the atmosphere above the height [g/cm2]; 0 at and above 120 km.
    """
    h_cm = float(height_m) * 100.0
    layer = max(i for i in range(5) if h_cm >= _FIT5_HLAY_CM[i])
    if layer < 4:
        return _FIT5_AATM[layer] + _FIT5_BATM[layer] * math.exp(
            -h_cm / _FIT5_CATM[layer]
        )
    return max(_FIT5_AATM[4] - _FIT5_BATM[4] * h_cm / _FIT5_CATM[4], 0.0)


def fit5_height_m(depth_gcm2, tolerance_m=1e-4):
    """Height at which the 5-layer fit has the given vertical depth [m] (bisection).

    Parameters
    ----------
    depth_gcm2 : float
        Vertical depth (CORSIKA7 FIXCHI) [g/cm2], strictly between 0 and the depth at sea level.
    tolerance_m : float
        Bisection stop criterion [m].

    Returns
    -------
    float
        Height above sea level [m].

    Raises
    ------
    SiteInputError
        If the depth is outside the range of the fit.
    """
    top = fit5_thickness_gcm2(0.0)
    if not 0.0 < depth_gcm2 < top:
        raise SiteInputError(
            f"depth {depth_gcm2} g/cm2 outside the 5-layer fit range (0, {top})"
        )
    lo, hi = 0.0, _FIT5_TOP_M
    while hi - lo > tolerance_m:
        mid = 0.5 * (lo + hi)
        if fit5_thickness_gcm2(mid) > depth_gcm2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def table_height_m(depth_gcm2, altitude_km, thickness_gcm2):
    """Height of a vertical depth by linear interpolation of an atmospheric table [m].

    Parameters
    ----------
    depth_gcm2 : float
        Vertical depth [g/cm2].
    altitude_km : array_like
        Table altitudes [km], increasing.
    thickness_gcm2 : array_like
        Table vertical thickness above each altitude [g/cm2], decreasing.

    Returns
    -------
    float
        Height [m].

    Raises
    ------
    SiteInputError
        If the depth is outside the table.
    """
    alt = np.asarray(altitude_km, dtype=float)
    thick = np.asarray(thickness_gcm2, dtype=float)
    if not thick[-1] <= depth_gcm2 <= thick[0]:
        raise SiteInputError(
            f"depth {depth_gcm2} g/cm2 outside the table range [{thick[-1]}, {thick[0]}]"
        )
    return 1000.0 * float(np.interp(depth_gcm2, thick[::-1], alt[::-1]))


def read_profile_table(path):
    """Altitude [km], density [g/cm3] and thickness [g/cm2] of an atmospheric profile table.

    Accepts an ECSV table (a header line with column names) or a table without a header whose first
    three columns are altitude, density and thickness (the converted tables written for CORSIKA).
    ``#`` lines are comments.
    """
    header = None
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            fields = text.split()
            try:
                rows.append([float(v) for v in fields])
            except ValueError:
                if header is not None or rows:
                    raise SiteInputError(f"non-numeric row in {path}: {text!r}")
                header = fields
    if not rows:
        raise SiteInputError(f"no table in {path}")
    array = np.asarray(rows, dtype=float)
    if header is None:
        cols = (0, 1, 2)
    else:
        try:
            cols = tuple(
                header.index(name) for name in ("altitude", "density", "thickness")
            )
        except ValueError as exc:
            raise SiteInputError(
                f"{path}: need altitude, density, thickness columns"
            ) from exc
    return array[:, cols[0]], array[:, cols[1]], array[:, cols[2]]


def c7_start_height_m(depth_gcm2, altitude_km, thickness_gcm2):
    """Height [m] of a FIXCHI vertical depth, by log-thickness interpolation of the table.

    CORSIKA7 converts the FIXCHI depth to a height with its own interpolation of the atmosphere
    table (cubic spline of log-thickness, atmo.c). Log-linear interpolation of the thickness column
    reproduces the height recorded by C7 in the IACT header (starting_height) to about 1.1 m for the
    North profile and 0.01 m for the tropical profile; the analysis uses the header value.
    """
    alt = np.asarray(altitude_km, dtype=float) * 1000.0
    thick = np.asarray(thickness_gcm2, dtype=float)
    keep = thick > 0.0  # the top node has zero thickness
    alt, thick = alt[keep], thick[keep]
    if not thick.min() < depth_gcm2 < thick.max():
        raise SiteInputError(
            f"depth {depth_gcm2} g/cm2 outside the table thickness range"
        )
    order = np.argsort(thick)
    return float(np.interp(np.log(depth_gcm2), np.log(thick[order]), alt[order]))


def c8_injection_height_m(depth_gcm2, altitude_km, density_gcm3):
    """Height [m] where the vertical depth above it, the integral of rho dh, equals depth_gcm2.

    Port of CORSIKA8 FlatInterpolatedMedium: density is interpolated linearly in log(rho) against
    log(altitude) between table nodes and integrated exactly per segment. Nodes at altitude 0 are
    not used (log of altitude).
    """
    h = np.asarray(altitude_km, dtype=float) * 1000.0
    rho = np.asarray(density_gcm3, dtype=float)
    keep = (h > 0.0) & (rho > 0.0)
    h, rho = h[keep], rho[keep]
    order = np.argsort(h)
    h, rho = h[order], rho[order]
    if len(h) < 2:
        raise SiteInputError("need at least two table nodes above sea level")

    def segment(i, lo, hi):
        slope = math.log(rho[i + 1] / rho[i]) / math.log(h[i + 1] / h[i])
        scale = rho[i] * h[i] ** (-slope)  # rho(h) = scale * h**slope, h in m
        if abs(slope + 1.0) < 1e-9:
            integral = scale * math.log(hi / lo)
        else:
            integral = (
                scale * (hi ** (slope + 1.0) - lo ** (slope + 1.0)) / (slope + 1.0)
            )
        return integral * 100.0  # g/cm2: rho [g/cm3] * dh [cm]

    def depth_above(height):
        total = 0.0
        for i in range(len(h) - 1):
            if h[i + 1] <= height:
                continue
            total += segment(i, max(h[i], height), h[i + 1])
        return total

    if not depth_above(h[0]) >= depth_gcm2 >= depth_above(h[-1]):
        raise SiteInputError(f"depth {depth_gcm2} g/cm2 outside the table range")
    lo, hi = float(h[0]), float(h[-1])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if depth_above(mid) > depth_gcm2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def c7_fixchi_time_shift_ns(start_height_m, zenith_deg):
    """Time added to C7 times for a FIXCHI start [ns].

    The IACT ``toffset`` assumes the particle clock starts at 120 km; a start at a lower height
    needs the path (120 km - h) / cos(theta) divided by c.

    Parameters
    ----------
    start_height_m : float
        Injection height [m].
    zenith_deg : float
        Zenith angle [deg].

    Returns
    -------
    float
        Shift [ns].
    """
    path_m = (C7_TIME_REFERENCE_ALTITUDE_M - float(start_height_m)) / math.cos(
        math.radians(zenith_deg)
    )
    return path_m / C_M_PER_NS


def c7_phi_deg(arrival_azimuth_deg, rotation_deg=0.0):
    """CORSIKA7 PHIP for a geographic arrival azimuth, with the geomagnetic alignment [deg].

    Follows simtools ``geographic_to_corsika_azimuth`` (``(180 - az) mod 360``) plus the site's
    ``geomag_rotation`` (the ARRANG value) as in ``_to_corsika_phi``.

    Parameters
    ----------
    arrival_azimuth_deg : float
        Geographic arrival azimuth, clockwise from north [deg].
    rotation_deg : float
        Geomagnetic rotation (ARRANG) [deg].

    Returns
    -------
    float
        PHIP in [0, 360).
    """
    return ((180.0 - float(arrival_azimuth_deg)) % 360.0 + float(rotation_deg)) % 360.0


ATMPROF_COLUMNS = (
    "altitude",
    "density",
    "thickness",
    "refractive_index",
    "temperature",
    "pressure",
    "water_vapor_partial_pressure",
)


def write_atmprof(ecsv_path, out_path):
    """Write a simulation-models atmospheric profile (ECSV) as a CORSIKA atmprof table.

    Columns: altitude [km], density [g/cm3], thickness [g/cm2], n-1, T [K], p [mbar], pw/p,
    in the order and units of the ECSV file (which records the sim_telarray atmprof layout).
    """
    header = None
    rows = []
    for line in Path(ecsv_path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if header is None:
            header = fields
            continue
        rows.append(fields)
    if header is None or tuple(header[: len(ATMPROF_COLUMNS)]) != ATMPROF_COLUMNS:
        raise ValueError(
            f"unexpected atmospheric profile columns in {ecsv_path}: {header}"
        )
    lines = [
        f"# Atmospheric profile converted from {Path(ecsv_path).name} by corsika8-validation",
        "#Col. #1          #2           #3            #4        [ #5 ]     [ #6 ]       [ # 7 ]",
        "# Alt [km]    rho [g/cm^3] thick [g/cm^2]    n-1        T [K]    p [mbar]      pw / p",
    ]
    for r in rows:
        v = [float(x) for x in r[: len(ATMPROF_COLUMNS)]]
        lines.append(
            f"{v[0]:10.3f} {v[1]:13.5E} {v[2]:13.5E} {v[3]:13.5E} {v[4]:9.2f} {v[5]:13.5E} {v[6]:13.5E}"
        )
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(out_path)


def c8_bz_up_ut(bz_down_ut):
    """Vertical field component with z up (C8 convention) from the C7 downward convention [uT]."""
    return -float(bz_down_ut)


def starting_grammage_gcm2(entries, primary_particle, telescope_designs):
    """Starting grammage of a primary for the telescope types, as simtools selects it [g/cm2].

    Port of ``CorsikaConfig._get_starting_grammage_value``: entries matching the telescope design
    models and the primary are used (minimum); otherwise the ``default`` entries; 0 if none.

    Parameters
    ----------
    entries : list of dict
        ``corsika_starting_grammage`` values: keys ``instrument`` (optional), ``primary_particle``,
        ``value``.
    primary_particle : str
        Primary name, e.g. ``muon-``.
    telescope_designs : iterable of str
        Design model of each telescope.

    Returns
    -------
    float
        Starting grammage [g/cm2].
    """
    tel_types = set(telescope_designs)
    matched, defaults = [], []
    for config in entries:
        if config.get("instrument") is None or config.get("instrument") in tel_types:
            if config["primary_particle"] == primary_particle:
                matched.append(config["value"])
            elif config["primary_particle"] == "default":
                defaults.append(config["value"])
    chosen = matched if matched else defaults
    return min(chosen) if chosen else 0.0


def sphere_height_violations(telescopes):
    """Telescopes whose sphere centre is below its radius (C7 IACT code requires z >= r).

    Parameters
    ----------
    telescopes : list of dict
        Entries with ``element``, ``z_m`` and ``sphere_radius_m``.

    Returns
    -------
    list of str
        Element names with z < r.
    """
    return [t["element"] for t in telescopes if t["z_m"] < t["sphere_radius_m"]]


def read_atmosphere_table(path):
    """Read altitude (km) and thickness (g/cm2) from an atmospheric profile ECSV table.

    Parameters
    ----------
    path : Path
        ECSV file with columns ``altitude`` [km] and ``thickness`` [g/cm2].

    Returns
    -------
    tuple of np.ndarray
        Altitudes [km] and thicknesses [g/cm2].
    """
    header = None
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if header is None:
                header = fields
                continue
            rows.append([float(v) for v in fields])
    if header is None or not rows:
        raise SiteInputError(f"no table in {path}")
    array = np.asarray(rows)
    return array[:, header.index("altitude")], array[:, header.index("thickness")]


# ----------------------------------------------------------------------------------------------
# Model access
# ----------------------------------------------------------------------------------------------


def default_models_dir():
    """Model checkout: ``$C8VAL_WORKSPACE/simulation-models`` (the repository parent by default)."""
    workspace = Path(
        os.environ.get("C8VAL_WORKSPACE", Path(__file__).resolve().parents[3])
    )
    return workspace / "simulation-models"


def _model_root(models_dir):
    """Directory holding ``model_parameters/`` and ``productions/``."""
    base = Path(models_dir).expanduser()
    for candidate in (base, base / "simulation-models"):
        if (candidate / "model_parameters").is_dir() and (
            candidate / "productions"
        ).is_dir():
            return candidate.resolve()
    raise SiteInputError(f"no model_parameters/ and productions/ under {base}")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise SiteInputError(f"model file not found: {path}") from exc


def _head_commit_from_files(root):
    """HEAD commit read from the .git directory (no git binary needed)."""
    for directory in (root, *root.parents):
        git_dir = directory / ".git"
        if git_dir.is_dir():
            break
    else:
        return None
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    ref_file = git_dir / ref
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    return None


def _git_commit(root):
    """Commit of the model checkout and whether its model data are modified (None if unknown)."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = (
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "status",
                    "--porcelain",
                    "--",
                    "model_parameters",
                    "productions",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            != ""
        )
        return commit, dirty
    except OSError, subprocess.CalledProcessError:
        return _head_commit_from_files(root) or "unknown", None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _Models:
    """Access to one model checkout for one production version."""

    def __init__(self, root, model_version):
        self.root = root
        self.model_version = str(model_version)

    def production(self, table):
        return _load_json(
            self.root / "productions" / self.model_version / f"{table}.json"
        )

    def parameter(self, instrument, name, version):
        """Return (JSON document, path relative to the model root)."""
        path = (
            self.root
            / "model_parameters"
            / instrument
            / name
            / f"{name}-{version}.json"
        )
        return _load_json(path), path.relative_to(self.root).as_posix()

    def value(self, instrument, name, version):
        document, rel = self.parameter(instrument, name, version)
        return document["value"], document.get("unit"), rel


def _entry(value, unit, source):
    return {"value": value, "unit": unit, "source": source}


def _site_entry(models, obs, name, versions):
    value, unit, rel = models.value(obs, name, versions[name])
    return _entry(value, unit, rel)


# ----------------------------------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------------------------------


def resolve(site, model_version, models_dir, layout=None):
    """Resolve the C7 site and array inputs of one production from the model checkout.

    Parameters
    ----------
    site : str
        ``North`` or ``South``.
    model_version : str
        Production version, e.g. ``8.0.0``.
    models_dir : str or Path or None
        Directory with ``model_parameters/`` and ``productions/`` (or its parent, the git
        checkout). None uses :func:`default_models_dir`.
    layout : str or None
        Array layout name from the site's ``array_layouts`` table. None uses its first entry.

    Returns
    -------
    dict
        Resolved inputs (see ``fixtures/site/README.md``); every value has ``value``, ``unit`` and
        ``source`` (path relative to the model root, of the parameter file).

    Raises
    ------
    SiteInputError
        On an unknown site, layout or missing model file.
    """
    if site not in SITES:
        raise SiteInputError(f"unknown site {site!r}; use one of {sorted(SITES)}")
    root = _model_root(models_dir if models_dir is not None else default_models_dir())
    obs = SITES[site]
    models = _Models(root, model_version)

    site_versions = models.production(obs)["parameters"][obs]
    global_versions = models.production("configuration_corsika")["parameters"]["global"]

    def site_par(name):
        return _site_entry(models, obs, name, site_versions)

    def global_par(name):
        return _site_entry(models, "global", name, global_versions)

    layouts_entry = site_par("array_layouts")
    layouts = {item["name"]: item["elements"] for item in layouts_entry["value"]}
    layout_name = layout if layout is not None else layouts_entry["value"][0]["name"]
    if layout_name not in layouts:
        raise SiteInputError(f"layout {layout_name!r} not in {obs} array_layouts")

    obs_level_m = site_par("corsika_observation_level")
    atmosphere_name = site_par("atmospheric_profile")
    profile_source = (
        root
        / "model_parameters"
        / obs
        / "atmospheric_profile"
        / atmosphere_name["value"]
    )
    if not str(atmosphere_name["value"]).lower().endswith(".ecsv"):
        raise SiteInputError("only ECSV atmospheric profiles are supported")
    telescopes = [
        _resolve_telescope(models, element) for element in layouts[layout_name]
    ]

    commit, dirty = _git_commit(root)
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "site": site,
        "instrument": obs,
        "model_version": str(model_version),
        "models_dir": str(root),
        "models_commit": commit,
        "models_dirty": dirty,
        "observation_level_m": obs_level_m,
        "reference_point_altitude_m": site_par("reference_point_altitude"),
        "magnetic_field": {
            "convention": (
                "bx_north_ut: horizontal, along C7 x (magnetic north). bz_down_ut: vertical, "
                "positive downwards (CORSIKA7 MAGNET BZ). bz_up_ut = -bz_down_ut (z up)."
            ),
            "bx_north_ut": _entry(
                site_par("geomag_horizontal")["value"],
                "uT",
                site_par("geomag_horizontal")["source"],
            ),
            "bz_down_ut": _entry(
                site_par("geomag_vertical")["value"],
                "uT",
                site_par("geomag_vertical")["source"],
            ),
            "bz_up_ut": _entry(
                c8_bz_up_ut(site_par("geomag_vertical")["value"]),
                "uT",
                "derived: -bz_down_ut",
            ),
        },
        "arrang_deg": site_par("geomag_rotation"),
        "atmosphere": {
            "c7_file": Path(str(atmosphere_name["value"])).with_suffix(".dat").name,
            "source": profile_source.relative_to(root).as_posix(),
            "sha256": _sha256(profile_source),
            "format": "ECSV (altitude km, density, thickness g/cm2, refractive_index, ...)",
        },
        "layout": {
            "name": layout_name,
            "default": layout is None,
            "elements": layouts[layout_name],
            "source": layouts_entry["source"],
        },
        "telescopes": telescopes,
        "ecuts_gev": global_par("corsika_particle_kinetic_energy_cutoff"),
        "cwavlg_nm": global_par("corsika_cherenkov_photon_wavelength_range"),
        "cersiz": global_par("corsika_cherenkov_photon_bunch_size"),
        "max_bunches": global_par("corsika_iact_max_bunches"),
        "starting_grammage_gcm2": global_par("corsika_starting_grammage"),
        "longi_step_gcm2": global_par("corsika_longitudinal_shower_development"),
        "energy_limits_gev": _entry(
            None,
            "GeV",
            "not a model parameter: set per case (C7 ERANGE, C8 --energy_range)",
        ),
    }


def _resolve_telescope(models, element):
    prod = models.production(element)
    try:
        design = prod["design_model"][element]
        position_version = prod["parameters"][element]["array_element_position_ground"]
    except KeyError as exc:
        raise SiteInputError(f"production of {element} lacks {exc}") from exc
    position, position_unit, position_rel = models.value(
        element, "array_element_position_ground", position_version
    )
    design_versions = models.production(design)["parameters"][design]
    radius, radius_unit, radius_rel = models.value(
        design, "telescope_sphere_radius", design_versions["telescope_sphere_radius"]
    )
    if position_unit != "m" or radius_unit != "m":
        raise SiteInputError(
            f"unexpected units for {element}: {position_unit}, {radius_unit}"
        )
    return {
        "element": element,
        "design_model": design,
        "x_m": float(position[0]),
        "y_m": float(position[1]),
        "z_m": float(position[2]),
        "sphere_radius_m": float(radius),
        "source": {"position": position_rel, "sphere_radius": radius_rel},
    }


# ----------------------------------------------------------------------------------------------
# Matching to C7 cards and C8 arguments
# ----------------------------------------------------------------------------------------------


def _num(value):
    """Format a number for a card or argument: integers without decimals."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.10g}"


def _item(c7, c8, status, reason=None, source=None):
    item = {"c7": c7, "c8": c8, "status": status}
    if reason:
        item["reason"] = reason
    if source:
        item["source"] = source
    return item


def _site_items(resolved):
    """Items derived from the resolved site model."""
    field = resolved["magnetic_field"]
    bx = field["bx_north_ut"]["value"]
    bz = field["bz_down_ut"]["value"]
    rot = resolved["arrang_deg"]["value"]
    obs_m = resolved["observation_level_m"]["value"]
    items = {}
    # C8 c8_air_shower --magnetic-field BX BZ and --arrang take the CORSIKA7 MAGNET and
    # ARRANG conventions (corsika8-gm branch 202612-corsika8-cherenkov)
    items["magnet"] = _item(
        f"MAGNET {_num(bx)} {_num(bz)}",
        ["--magnetic-field", _num(bx), _num(bz)],
        STATUS_MATCHED,
        source=[field["bx_north_ut"]["source"], field["bz_down_ut"]["source"]],
    )
    items["arrang"] = _item(
        f"ARRANG {_num(rot)}",
        ["--arrang", _num(rot)],
        STATUS_MATCHED,
        source=[resolved["arrang_deg"]["source"]],
    )
    items["obslev"] = _item(
        f"OBSLEV {_num(obs_m * 100.0)}",
        ["--observation-level", _num(obs_m)],
        STATUS_MATCHED,
        source=[resolved["observation_level_m"]["source"]],
    )
    atm = resolved["atmosphere"]
    items["atmosphere"] = _item(
        ["ATMOSPHERE 99 Y", f"IACT ATMOFILE {atm['c7_file']}"],
        ["--atmosphere", atm["c7_file"]],
        STATUS_MATCHED,
        source=[atm["source"]],
    )
    items["telescopes"] = _telescope_item(resolved["telescopes"])
    ecuts = resolved["ecuts_gev"]["value"]
    h, mu, e, g = ecuts
    if e == g:
        items["ecuts"] = _item(
            f"ECUTS {_num(h)} {_num(mu)} {_num(e)} {_num(g)}",
            ["--hadcut", _num(h), "--mucut", _num(mu), "--emcut", _num(e)],
            STATUS_MATCHED,
            source=[resolved["ecuts_gev"]["source"]],
        )
    else:
        items["ecuts"] = _item(
            f"ECUTS {_num(h)} {_num(mu)} {_num(e)} {_num(g)}",
            None,
            STATUS_UNMATCHED,
            "C8 has one cut (--emcut) for electrons and photons; C7 cuts differ",
            [resolved["ecuts_gev"]["source"]],
        )
    wl = resolved["cwavlg_nm"]["value"]
    items["cwavlg"] = _item(
        f"CWAVLG {_num(wl[0])} {_num(wl[1])}",
        ["--cher-wlmin", _num(wl[0]), "--cher-wlmax", _num(wl[1])],
        STATUS_MATCHED,
        source=[resolved["cwavlg_nm"]["source"]],
    )
    bunch = resolved["cersiz"]["value"]
    items["cersiz"] = _item(
        f"CERSIZ {_num(bunch)}",
        ["--cher-bunch", _num(bunch)],
        STATUS_MATCHED,
        source=[resolved["cersiz"]["source"]],
    )
    max_bunches = int(resolved["max_bunches"]["value"])
    if max_bunches == 1:
        mb_c8, mb_status = None, STATUS_UNMATCHED
        mb_reason = "C8 does not support --cher-max-bunches 1 (use 0 or at least 2)"
    else:
        mb_c8, mb_status, mb_reason = (
            ["--cher-max-bunches", str(max_bunches)],
            STATUS_MATCHED,
            None,
        )
    items["max_bunches"] = _item(
        f"MAX_BUNCHES {max_bunches}",
        mb_c8,
        mb_status,
        mb_reason,
        [resolved["max_bunches"]["source"]],
    )
    return items


def _telescope_item(telescopes):
    if not telescopes:
        return _item([], None, STATUS_UNMATCHED, "layout has no telescopes")
    lines = [
        f"TELESCOPE\t{t['x_m'] * 100:.3f}\t{t['y_m'] * 100:.3f}\t{t['z_m'] * 100:.3f}"
        f"\t{t['sphere_radius_m'] * 100:.3f}\t# {t['element']}"
        for t in telescopes
    ]
    sources = sorted({s for t in telescopes for s in t["source"].values()})
    bad = sphere_height_violations(telescopes)
    if bad:
        return _item(
            lines,
            None,
            STATUS_UNMATCHED,
            f"sphere centre below its radius (z < r, C7 requires z >= r): {bad}",
            sources,
        )
    c8 = [
        "--cher-obs-x",
        *[_num(t["x_m"]) for t in telescopes],
        "--cher-obs-y",
        *[_num(t["y_m"]) for t in telescopes],
        "--cher-obs-z",
        *[_num(t["z_m"]) for t in telescopes],
        "--cher-obs-radius",
        *[_num(t["sphere_radius_m"]) for t in telescopes],
    ]
    return _item(
        lines,
        c8,
        STATUS_MATCHED,
        "C8 observer frame assumed identical to the C7 frame (x north, y west, z up "
        "above the observation level); to be confirmed",
        sources,
    )


def _run_items(run):
    """Items that depend on the run (case) rather than on the site."""
    items = {}
    if "energy_range_gev" in run:
        lo, hi = run["energy_range_gev"]
        items["erange"] = _item(
            f"ERANGE {_num(lo)} {_num(hi)}",
            ["--energy_range", _num(lo), _num(hi)],
            STATUS_MATCHED,
        )
    if "viewcone_deg" in run:
        inner, outer = run["viewcone_deg"]
        if inner == 0 and outer == 0:
            items["viewcone"] = _item(
                f"VIEWCONE {_num(inner)} {_num(outer)}",
                [],
                STATUS_MATCHED,
                "no view cone: fixed direction",
            )
        else:
            items["viewcone"] = _item(
                f"VIEWCONE {_num(inner)} {_num(outer)}",
                None,
                STATUS_UNMATCHED,
                "C8 has no view cone option (diffuse samples need VIEWCONE support)",
            )
    if "core_scatter" in run:
        n, radius_m = run["core_scatter"]
        items["cscat"] = _item(
            f"CSCAT {_num(n)} {_num(radius_m * 100.0)} 0.0",
            [
                "--cher-scatter-n",
                _num(n),
                "--cher-scatter-x",
                _num(radius_m),
                "--cher-scatter-y",
                "0",
            ],
            STATUS_MATCHED,
            "disk of radius (C8 --cher-scatter-x with y = 0); C8 plane 'shower'",
        )
    if "hadronic_model" in run:
        model = run["hadronic_model"]
        transition = run.get("transition_gev")
        c7 = [f"HILOW {_num(transition)}"] if transition is not None else []
        if model in C8_HADRONIC_MODELS and transition is not None:
            items["hadronic"] = _item(
                c7, ["-M", model, "-T", _num(transition)], STATUS_MATCHED
            )
        else:
            items["hadronic"] = _item(
                c7,
                None,
                STATUS_UNMATCHED,
                f"hadronic model {model!r} or transition not in the C8 set",
            )
    return items


def _phip_item(resolved, azimuth_deg):
    """PHIP with the geomagnetic alignment; C8 --azimuth takes PHIP and subtracts --arrang."""
    rot = resolved["arrang_deg"]["value"]
    phi = c7_phi_deg(azimuth_deg, rot)
    return _item(
        [f"PHIP {_num(phi)} {_num(phi)}"], ["--azimuth", _num(phi)], STATUS_MATCHED
    )


def match(resolved, overrides=None, run=None):
    """Match resolved inputs to C7 cards and C8 arguments, item by item.

    Parameters
    ----------
    resolved : dict
        Output of :func:`resolve`.
    overrides : dict or None
        Explicit diagnostic overrides, ``{"c7": {item: value}, "c8": {item: argv}}``, with item
        keys from ``ITEM_KEYS`` (e.g. ``"ecuts"``). Keys that match no item are listed in
        ``overrides_unused``.
    run : dict or None
        Run-level inputs of the case: ``energy_range_gev`` [lo, hi], ``viewcone_deg`` [in, out],
        ``core_scatter`` [n, radius_m], ``hadronic_model``, ``transition_gev``, ``azimuth_deg``.
        Only the given items are checked.

    Returns
    -------
    dict
        ``items``: item key to ``{c7, c8, status, reason?, source?, override?}``, where ``status``
        is ``matched``, ``unmatched`` or ``overridden``; ``overrides`` (as given) and
        ``overrides_unused``.
    """
    run = dict(run or {})
    overrides = overrides or {}
    c7_over = dict(overrides.get("c7", {}))
    c8_over = dict(overrides.get("c8", {}))

    items = _site_items(resolved)
    items.update(_run_items(run))
    if "azimuth_deg" in run:
        items["phip"] = _phip_item(resolved, run["azimuth_deg"])

    for key in sorted(set(c7_over) | set(c8_over)):
        if key not in ITEM_KEYS:
            continue
        base = items.get(key, _item(None, None, STATUS_UNMATCHED))
        if key in c7_over:
            base["c7"] = c7_over[key]
        if key in c8_over:
            base["c8"] = c8_over[key]
        base["status"] = STATUS_OVERRIDDEN
        base["override"] = {"c7": c7_over.get(key), "c8": c8_over.get(key)}
        items[key] = base

    ordered = {key: items[key] for key in ITEM_KEYS if key in items}
    unused = sorted((set(c7_over) | set(c8_over)) - set(ITEM_KEYS))
    return {
        "items": ordered,
        "overrides": {"c7": c7_over, "c8": c8_over},
        "overrides_unused": unused,
    }


def blocked_reasons(matched):
    """Reasons a case is BLOCKED: unmatched items not covered by an explicit override.

    Parameters
    ----------
    matched : dict
        Output of :func:`match`.

    Returns
    -------
    list of str
        One reason per unmatched item, empty if all items match or are overridden.
    """
    return [
        f"{key} ({item['c7']}): {item.get('reason', 'unmatched')}"
        for key, item in matched["items"].items()
        if item["status"] == STATUS_UNMATCHED
    ]


def blocked_metrics(reasons):
    """Metrics entry for a BLOCKED case: ``{"blocked": "..."}``, or ``{}`` without reasons."""
    return {"blocked": "; ".join(reasons)} if reasons else {}


# ----------------------------------------------------------------------------------------------
# Command line: c8val inputs
# ----------------------------------------------------------------------------------------------

_STRIP_FOR_CHECK = ("models_commit", "models_dirty", "models_dir")


def _check(path, models_dir_override=None):
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    if stored.get("schema") != SCHEMA or stored.get("schema_version") != SCHEMA_VERSION:
        raise SiteInputError(f"{path} is not a {SCHEMA} v{SCHEMA_VERSION} file")
    layout = stored["layout"]["name"] if not stored["layout"]["default"] else None
    fresh = resolve(
        stored["site"],
        stored["model_version"],
        models_dir_override or stored["models_dir"],
        layout,
    )
    # the written atmprof file (path, digest) is not part of the model resolution
    stored_cmp = dict(stored)
    if isinstance(stored_cmp.get("atmosphere"), dict):
        stored_cmp["atmosphere"] = {
            k: v
            for k, v in stored_cmp["atmosphere"].items()
            if k not in ("path", "path_sha256")
        }
    differing = sorted(
        key
        for key in set(stored_cmp) | set(fresh)
        if key not in _STRIP_FOR_CHECK and stored_cmp.get(key) != fresh.get(key)
    )
    if differing:
        print(
            f"{path}: differs from the model checkout in {differing}", file=sys.stderr
        )
        return EXIT_ERROR
    matched = match(stored)
    reasons = blocked_reasons(matched)
    print(f"{path}: consistent with models {stored['models_commit']}")
    if reasons:
        print("BLOCKED:")
        for reason in reasons:
            print(f"  {reason}")
        return EXIT_BLOCKED
    print("all site items matched")
    return EXIT_OK


def main(argv=None):
    """Run ``c8val inputs``: resolve site inputs, or check a resolved-inputs file.

    Parameters
    ----------
    argv : list of str or None
        Arguments after ``inputs`` (a leading ``inputs`` is accepted and ignored).

    Returns
    -------
    int
        0 resolved or consistent, 2 error, 3 BLOCKED (``--check`` with unmatched items).
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "inputs":
        args_list = args_list[1:]
    parser = argparse.ArgumentParser(prog="c8val inputs")
    parser.add_argument("--site", choices=sorted(SITES))
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--layout", default=None)
    parser.add_argument("--out", default=None, help="resolved-inputs.json to write")
    parser.add_argument("--check", default=None, metavar="RESOLVED_JSON")
    args = parser.parse_args(args_list)
    try:
        if args.check:
            return _check(args.check, args.models_dir)
        if not args.site:
            parser.error("--site is required unless --check is given")
        resolved = resolve(args.site, args.model_version, args.models_dir, args.layout)
    except SiteInputError as exc:
        print(f"c8val inputs: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.out:
        # the atmosphere as a CORSIKA atmprof text table next to resolved-inputs.json,
        # read by C7 (IACT ATMOFILE) and C8 (--atmosphere)
        atm = resolved["atmosphere"]
        dat = Path(args.out).resolve().parent / atm["c7_file"]
        dat.parent.mkdir(parents=True, exist_ok=True)
        write_atmprof(Path(resolved["models_dir"]) / atm["source"], dat)
        atm["path"] = str(dat)
        atm["path_sha256"] = hashlib.sha256(dat.read_bytes()).hexdigest()
    text = json.dumps(resolved, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
