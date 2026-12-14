"""Input cards (CORSIKA7) and argv (CORSIKA8) for one seed block, from a case dict.

Every legacy setting of ``scripts/level2/run-c7.sh`` and ``run-c8.sh`` is a default here.
Settings that cannot be expressed for the other code raise ``UnmatchedConfig`` (exit
status BLOCKED); every override is recorded in the returned ``BlockInputs``.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .seeds import block_seed, c7_seed_lines, n_blocks, shower_ids
from .site_inputs import c7_start_height_m, c8_injection_height_m, read_profile_table

# ---- container paths (single place to change) -------------------------------------
C7_BINARY = "/opt/corsika7/bin/corsika"  # run with stdin = card
C7_TABLES_DIR = "/tables/"  # interaction tables, bound read-only here
C7_CARD_NAME = "corsika7.inp"
C7_IACT_NAME = "telescope.iact"
C7_ATMOFILE_LEGACY = "atmprof1.dat"  # copied from C8VAL_WORKSPACE (also in the image at /opt/corsika7/bin)
C7_ATMOFILE_SITE = "atmosphere.dat"
C7_ATMOSPHERE_WORKSPACE = (
    "corsika7/bernlohr/atmprof1.dat"  # relative to C8VAL_WORKSPACE
)

C8_BINARY = "/opt/corsika8/bin/c8_air_shower"
C8_DATA_DIR = "/opt/corsika8/share/corsika/data"
C8_ATMOSPHERE_IMAGE = C8_DATA_DIR + "/CHERENKOV/atmosphere/atmprof1.dat"
C8_PROPOSAL_DIR = C8_DATA_DIR + "/PROPOSAL"  # writable bind of C8VAL_PROPOSAL
C8_OUT_NAME = "out"  # -f output directory, relative to the block directory
C8_ATMOSPHERE_SITE = "atmosphere.dat"

# ---- physics constants and defaults -----------------------------------------------
TOP_OF_ATMOSPHERE_M = (
    120_000.0  # C7 start without FIXHEI/FIXCHI and the IACT toffset reference
)
C8_PRODUCTION_INJECTION_M = (
    120_000.0  # C8 default is 112.75 km; production uses C7's 120 km
)
C_M_PER_NS = 0.299792458
LEGACY_B_UT = (50.0, 0.0)  # legacy cases: MAGNET 50 0 (C8 --magnetic-field 50 0)
LEGACY_ARRANG_DEG = 0.0

PRIMARIES = {  # name: (C7 PRMPAR, PDG)
    "gamma": (1, 22),
    "electron": (3, 11),
    "positron": (2, -11),
    "mu-": (6, 13),
    "mu+": (5, -13),
    "proton": (14, 2212),
}
C8_HADRON_MODELS = (
    "SIBYLL-2.3d",
    "QGSJet-II.04",
    "QGSJet-III",
    "EPOS-LHC",
    "EPOS-LHC-R",
    "Pythia8",
)
PROTON_HADRONIC = {"model": "EPOS-LHC-R", "transition_gev": 79.4328}
LEGACY_TELESCOPES = {
    "x_m": [0, 50, 100, 150, 200, 300, -100],
    "y_m": 0.0,
    "z_m": 12.5,
    "radius_m": 12.5,
}
LEGACY_CUTS_GEV = {"hadron": 0.3, "muon": 0.1, "em": 0.02, "gamma": 0.02}
LEGACY_CHER = {"wavelength_nm": [240.0, 1000.0], "bunch": 5, "refraction": True}
LEGACY_OBS_LEVEL_M = 2156.0

CASE_KEYS = {
    # common keys (design.md, "Case schema"); ignored here except id
    "id",
    "name",
    "stage",
    "kind",
    "description",
    "requires",
    "gates",
    "record",
    "analysis",
    "timeout",
    "commands",
    "_path",
    "pointing",
    "muon_impact_primary",
    # shower keys
    "inputs",
    "primary",
    "energy_gev",
    "zenith_deg",
    "azimuth_deg",
    "start",
    "showers",
    "block_size",
    "telescopes",
    "reuse",
    "overrides",
    "cuts_gev",
    "cherenkov",
    "magnetic_field_ut",
    "arrang_deg",
    "observation_level_m",
    "max_bunches",
    "impact_correction",
    "hadronic",
}
OVERRIDE_KEYS = {
    "c7": {
        "ecuts",
        "cwavlg",
        "cersiz",
        "cscat",
        "max_bunches",
        "hilow",
        "impact_correction",
        "magnet",
    },
    "c8": {
        "max_deflection_angle",
        "emcut",
        "hadcut",
        "mucut",
        "cher_wlmin",
        "cher_wlmax",
        "cher_bunch",
        "cher_refraction",
        "cher_max_bunches",
        "hadron_model",
        "transition_gev",
    },
}


class ConfigError(ValueError):
    """Invalid case or missing input (exit status ERROR)."""


class UnmatchedConfig(ConfigError):
    """A setting that the requested code cannot express (exit status BLOCKED)."""


@dataclass
class BlockInputs:
    family: str  # c7 or c8
    case_id: str
    block: int
    seed: int
    shower_ids: range
    binary: str
    card: str | None = None  # C7 card text
    card_name: str | None = None
    argv: list[str] | None = None  # C8 arguments (after the binary)
    atmosphere_source: str | None = None  # host file to copy into the block directory
    atmosphere_name: str | None = None
    atmosphere_mode: str = "legacy"
    time_shift_ns: float = 0.0
    overrides: list[dict] = field(default_factory=list)
    start_mode: str = "fixed_height"
    resolved_needed: bool = False
    c7_start_height_m: float | None = (
        None  # site fixed-depth start (C7 clock origin), m
    )
    c8_injection_height_m: float | None = None  # site fixed-depth injection (C8), m


# ---- number formatting -------------------------------------------------------------
def _f90(x: float) -> str:
    """Fortran-style real as in the legacy cards: 240. 0.3 0.02 5."""
    x = float(x)
    if x.is_integer():
        return f"{int(x)}."
    return f"{x:.10g}"


def _magnet(x: float) -> str:
    """MAGNET component as in the legacy cards (50.0 0.0), full precision otherwise."""
    x = float(x)
    return f"{x:.1f}" if x == round(x, 1) else f"{x:.10g}"


def _plain(x: float) -> str:
    """Plain number for command lines: 100, 12.5, 15001.15."""
    x = float(x)
    if x.is_integer():
        return str(int(x))
    return f"{x:.10g}"


def _fixed1(x: float) -> str:
    return f"{float(x):.1f}"


# ---- case loading and validation ----------------------------------------------------
def load_case(path: Path) -> dict:
    case = json.loads(Path(path).read_text())
    validate_case(case)
    return case


def find_case(arg: str, cases_root: Path) -> Path:
    """A case file given by path, or by its id (searched under ``cases_root``)."""
    p = Path(arg)
    if p.is_file():
        return p
    matches = []
    for f in sorted(Path(cases_root).rglob("*.json")):
        try:
            if json.loads(f.read_text()).get("id") == arg:
                matches.append(f)
        except OSError, ValueError:
            continue
    if len(matches) != 1:
        raise ConfigError(
            f"case {arg!r}: {len(matches)} files with this id under {cases_root}"
        )
    return matches[0]


def _check_keys(name: str, value: Any, allowed: set[str]) -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    extra = set(value) - allowed
    if extra:
        raise ConfigError(f"unknown key(s) in {name}: {sorted(extra)}")


def validate_case(case: dict) -> None:
    if case.get("kind") != "shower":
        return  # only shower cases are rendered here
    extra = set(case) - CASE_KEYS
    if extra:
        raise ConfigError(f"unknown case key(s): {sorted(extra)}")
    for key in ("id", "primary", "energy_gev", "zenith_deg", "showers", "block_size"):
        if key not in case:
            raise ConfigError(f"shower case lacks {key!r}")
    if case["primary"] not in PRIMARIES:
        raise UnmatchedConfig(f"primary {case['primary']!r} not in {sorted(PRIMARIES)}")
    n_blocks(int(case["showers"]), int(case["block_size"]))
    inputs = case.get("inputs", {"mode": "legacy"})
    _check_keys("inputs", inputs, {"mode", "site", "model_version"})
    mode = inputs.get("mode", "legacy")
    if mode == "legacy":
        if "site" in inputs or "model_version" in inputs:
            raise UnmatchedConfig(
                "inputs.site/model_version given with inputs.mode legacy"
            )
    elif mode == "site":
        if "site" not in inputs or "model_version" not in inputs:
            raise ConfigError("inputs.mode site needs site and model_version")
    else:
        raise ConfigError(f"inputs.mode {mode!r} unknown")
    start = case.get("start", {"mode": "fixed_height", "height_m": 25000.0})
    _check_keys("start", start, {"mode", "height_m", "depth_gcm2"})
    smode = start.get("mode")
    if smode == "fixed_height":
        if "height_m" not in start or "depth_gcm2" in start:
            raise ConfigError("fixed_height start needs height_m only")
    elif smode == "fixed_depth":
        if "depth_gcm2" not in start:
            raise ConfigError("fixed_depth start needs depth_gcm2")
        if mode == "legacy" and "height_m" not in start:
            raise ConfigError("legacy fixed_depth start needs depth_gcm2 and height_m")
        if mode == "site" and "height_m" in start:
            raise ConfigError(
                "site fixed_depth start takes depth_gcm2 only: the heights follow from the site atmosphere"
            )
    elif smode == "production":
        if set(start) - {"mode"}:
            raise ConfigError("production start takes no parameters")
    else:
        raise ConfigError(f"start.mode {smode!r} unknown")
    _check_keys(
        "telescopes",
        case.get("telescopes", LEGACY_TELESCOPES),
        {"x_m", "y_m", "z_m", "radius_m"},
    )
    _check_keys("reuse", case.get("reuse", {"n": 1, "radius_m": 0}), {"n", "radius_m"})
    _check_keys("cuts_gev", case.get("cuts_gev", LEGACY_CUTS_GEV), set(LEGACY_CUTS_GEV))
    _check_keys("cherenkov", case.get("cherenkov", LEGACY_CHER), set(LEGACY_CHER))
    _check_keys("hadronic", case.get("hadronic", {}), {"model", "transition_gev"})
    ov = case.get("overrides", {})
    _check_keys("overrides", ov, {"c7", "c8"})
    for code, values in ov.items():
        _check_keys(f"overrides.{code}", values, OVERRIDE_KEYS[code])


# ---- settings -----------------------------------------------------------------------
def _resolved_params(case: dict, resolved: dict | None) -> dict:
    """Atmosphere and observation level, from resolved-inputs.json in site mode."""
    if case.get("inputs", {}).get("mode", "legacy") == "legacy":
        return {
            "mode": "legacy",
            "obs_m": float(case.get("observation_level_m", LEGACY_OBS_LEVEL_M)),
        }
    if resolved is None:
        raise ConfigError(
            "inputs.mode site needs resolved-inputs.json (run c8val inputs)"
        )
    if "atmosphere" not in resolved or "observation_level_m" not in resolved:
        raise ConfigError(
            "resolved-inputs.json needs atmosphere and observation_level_m"
        )

    def value(entry):
        return entry["value"] if isinstance(entry, dict) else entry

    atm = resolved["atmosphere"]
    atm_path = atm.get("path") if isinstance(atm, dict) else atm
    if not atm_path:
        raise ConfigError(
            "resolved-inputs.json has no atmprof path (write it with c8val inputs --out)"
        )
    out = {
        "mode": "site",
        "obs_m": float(value(resolved["observation_level_m"])),
        "atmosphere_path": atm_path,
    }
    field = resolved.get("magnetic_field")
    if isinstance(field, dict):
        out["b_ut"] = (
            float(value(field["bx_north_ut"])),
            float(value(field["bz_down_ut"])),
        )
    elif "magnetic_field_ut" in resolved:
        out["b_ut"] = tuple(float(v) for v in resolved["magnetic_field_ut"])
    if "arrang_deg" in resolved:
        out["arrang"] = float(value(resolved["arrang_deg"]))
    return out


def _base(case: dict, block: int, code_family: str, resolved: dict | None) -> dict:
    """Canonical settings of a case (shared by both codes)."""
    prim_c7, pdg = PRIMARIES[case["primary"]]
    start = case.get("start", {"mode": "fixed_height", "height_m": 25000.0})
    smode = start.get("mode", "fixed_height")
    tel = {**LEGACY_TELESCOPES, **case.get("telescopes", {})}
    xs = [float(v) for v in tel["x_m"]]
    ys = tel["y_m"] if isinstance(tel["y_m"], list) else [float(tel["y_m"])] * len(xs)
    if len(ys) != len(xs):
        raise ConfigError("telescopes.y_m length differs from x_m")
    cuts = {**LEGACY_CUTS_GEV, **case.get("cuts_gev", {})}
    cher = {**LEGACY_CHER, **case.get("cherenkov", {})}
    reuse = {"n": 1, "radius_m": 0.0, **case.get("reuse", {})}
    hadronic = dict(PROTON_HADRONIC) if case["primary"] == "proton" else {}
    hadronic.update(case.get("hadronic", {}))
    if "model" in hadronic and hadronic["model"] not in C8_HADRON_MODELS:
        raise UnmatchedConfig(
            f"hadronic model {hadronic['model']!r} not available in C8"
        )
    res = _resolved_params(case, resolved)
    # field (C7 MAGNET BX BZ, uT) and array rotation (C7 ARRANG, deg): the site values, or
    # the case values, or the legacy 50 uT along magnetic north with ARRANG 0
    b_ut = tuple(
        float(v) for v in case.get("magnetic_field_ut", res.get("b_ut", LEGACY_B_UT))
    )
    arrang = float(case.get("arrang_deg", res.get("arrang", LEGACY_ARRANG_DEG)))
    imp = case.get("impact_correction", "on" if smode == "production" else "off")
    if imp not in ("on", "off"):
        raise ConfigError("impact_correction must be on or off")
    return {
        "case_id": case["id"],
        "block": block,
        "block_size": int(case["block_size"]),
        "seed": block_seed(case["id"], code_family, block),
        "primary_c7": prim_c7,
        "pdg": pdg,
        "energy": float(case["energy_gev"]),
        "zenith": float(case["zenith_deg"]),
        "azimuth": float(case.get("azimuth_deg", 0.0)),
        "smode": smode,
        "start": start,
        "obs_m": res["obs_m"],
        "res": res,
        "b_ut": b_ut,
        "arrang": arrang,
        "xs": xs,
        "ys": [float(v) for v in ys],
        "tel_z": float(tel["z_m"]),
        "tel_r": float(tel["radius_m"]),
        "cuts": {k: float(v) for k, v in cuts.items()},
        "cher": {
            "wl": [float(v) for v in cher["wavelength_nm"]],
            "bunch": float(cher["bunch"]),
            "refraction": bool(cher["refraction"]),
        },
        "reuse_n": int(reuse["n"]),
        "reuse_r": float(reuse["radius_m"]),
        "max_bunches": case.get("max_bunches"),
        "impact": imp,
        "hadronic": hadronic,
    }


def _site_heights(p: dict) -> dict:
    """Site fixed-depth starts: C7 start and C8 injection heights [m] from the resolved atmosphere.

    The C8 injection is where the integral of rho dh of the site table reaches the depth (C8
    FlatInterpolatedMedium); the C7 start is where C7 converts the FIXCHI depth (table thickness).
    """
    if p["res"]["mode"] != "site" or p["smode"] != "fixed_depth":
        return {}
    depth = float(p["start"]["depth_gcm2"])
    alt_km, rho, thick = read_profile_table(p["res"]["atmosphere_path"])
    return {
        "c7_start_m": c7_start_height_m(depth, alt_km, thick),
        "c8_injection_m": c8_injection_height_m(depth, alt_km, rho),
    }


def _time_shift_ns(p: dict) -> float:
    """C7 time zero with FIXCHI: (120 km - h_start)/cos(theta)/c, in ns (design.md)."""
    if p["smode"] != "fixed_depth":
        return 0.0
    h = p.get("c7_start_m")
    if h is None:
        h = float(p["start"]["height_m"])
    h = float(h)
    return (TOP_OF_ATMOSPHERE_M - h) / math.cos(math.radians(p["zenith"])) / C_M_PER_NS


def _check_match(p: dict) -> None:
    """Refuse settings that the C8 build cannot express."""
    if p["cuts"]["gamma"] != p["cuts"]["em"]:
        raise UnmatchedConfig(
            "C8 has one em cut for e+-/gamma: cuts_gev.gamma must equal cuts_gev.em"
        )
    if not p["cher"]["refraction"]:
        raise UnmatchedConfig(
            "C7 card always uses refraction: cherenkov.refraction must be true"
        )
    if p["tel_z"] < p["tel_r"]:
        raise UnmatchedConfig(
            "C7 raises telescopes with z < radius (IACT grid mode) and C8 does not: "
            "telescopes.z_m must be at least radius_m"
        )
    if (
        p["smode"] == "fixed_depth"
        and p.get("c8_injection_m") is None
        and p["start"].get("height_m") is None
    ):
        raise UnmatchedConfig("fixed_depth needs height_m for the C8 injection point")


def _overrides(case: dict, code: str, params: dict, record: list[dict]) -> dict:
    for key, value in case.get("overrides", {}).get(code, {}).items():
        old = params.get(key)
        params[key] = value
        record.append({"code": code, "key": key, "default": old, "value": value})
    return params


# ---- C7 -----------------------------------------------------------------------------
def _c7_params(p: dict, overrides: dict, record: list[dict]) -> dict:
    c7 = {
        "ecuts": [
            p["cuts"]["hadron"],
            p["cuts"]["muon"],
            p["cuts"]["em"],
            p["cuts"]["gamma"],
        ],
        "cwavlg": p["cher"]["wl"],
        "cersiz": p["cher"]["bunch"],
        "cscat": [p["reuse_n"], p["reuse_r"]],
        "max_bunches": p["max_bunches"],
        "hilow": p["hadronic"].get("transition_gev"),
        "impact_correction": p["impact"],
        "magnet": list(p["b_ut"]),
        "arrang": p["arrang"],
    }
    return _overrides({"overrides": overrides}, "c7", c7, record)


def render_c7_card(p: dict, c7: dict, *, atmofile: str) -> str:
    lines = [
        "RUNNR 1",
        "EVTNR 1",
        f"NSHOW {p['block_size']}",
        f"PRMPAR {p['primary_c7']}",
    ]
    if c7["hilow"] is not None:
        lines.append(f"HILOW {_f90(c7['hilow'])}")
    e, z, az = _plain(p["energy"]), _plain(p["zenith"]), _f90(p["azimuth"])
    lines += [
        "ESLOPE -2.0",
        f"ERANGE {e} {e}",
        f"THETAP {z} {z}",
        f"PHIP {az} {az}",
        "VIEWCONE 0. 0.",
    ]
    lines += c7_seed_lines(p["seed"])
    lines += [
        f"OBSLEV {_f90(p['obs_m'] * 100)}",
        "ATMOSPHERE 99 Y",
        f"IACT ATMOFILE {atmofile}",
    ]
    if c7["impact_correction"] == "off":
        lines.append("IACT impact_correction off")
    lines.append(f"MAGNET {_magnet(c7['magnet'][0])} {_magnet(c7['magnet'][1])}")
    lines += [
        f"ARRANG {_f90(c7['arrang'])}",
        "ECUTS " + " ".join(_f90(v) for v in c7["ecuts"]),
        f"CERSIZ {_f90(c7['cersiz'])}",
        "CWAVLG " + " ".join(_f90(v) for v in c7["cwavlg"]),
        "CERFIL 0",
        f"CSCAT {int(c7['cscat'][0])} {_f90(c7['cscat'][1] * 100)} 0.",
    ]
    if c7["max_bunches"] is not None:
        lines.append(f"IACT MAX_BUNCHES {int(c7['max_bunches'])}")
    for x, y in zip(p["xs"], p["ys"]):
        lines.append(
            f"TELESCOPE {x * 100:.1f} {y * 100:.1f} {p['tel_z'] * 100:.1f} {p['tel_r'] * 100:.1f}"
        )
    lines += ["LONGI T 10. F T", "MAXPRT 0"]
    smode = p["smode"]
    if smode == "fixed_height":
        lines.append(f"FIXHEI {p['start']['height_m'] * 100:.1f} 0")
    elif smode == "fixed_depth":
        lines.append(f"FIXCHI {_trim(p['start']['depth_gcm2'])}")
    lines += ["TSTART T", "MUADDI F", "MUMULT T", "ECTMAP 1.e6"]
    t = C7_TABLES_DIR
    lines += [
        f"EPOPAR fname pathnx {t}",
        f"EPOPAR fname inics {t}epos.inics",
        f"EPOPAR fname iniev {t}epos.iniev",
        f"EPOPAR fname inirj {t}epos.inirj",
        f"EPOPAR fname initl {t}epos.initl",
        f"EPOPAR fname hpf {t}tables.dat",
        "EPOPAR fname check none",
        "EPOPAR fname histo none",
        "EPOPAR fname data none",
        "EPOPAR fname copy none",
        f"DATDIR {t}",
        "DIRECT ./",
        f"TELFIL {C7_IACT_NAME}",
        "EXIT",
    ]
    return "\n".join(lines) + "\n"


def _trim(x: float) -> str:
    return f"{float(x):.10g}"


# ---- C8 -----------------------------------------------------------------------------
def _c8_params(p: dict, overrides: dict, record: list[dict]) -> dict:
    c8 = {
        "max_deflection_angle": None,
        "emcut": p["cuts"]["em"],
        "hadcut": p["cuts"]["hadron"],
        "mucut": p["cuts"]["muon"],
        "cher_wlmin": p["cher"]["wl"][0],
        "cher_wlmax": p["cher"]["wl"][1],
        "cher_bunch": p["cher"]["bunch"],
        "cher_refraction": p["cher"]["refraction"],
        "cher_max_bunches": p["max_bunches"],
        "hadron_model": p["hadronic"].get("model"),
        "transition_gev": p["hadronic"].get("transition_gev"),
    }
    return _overrides({"overrides": overrides}, "c8", c8, record)


def render_c8_argv(p: dict, c8: dict, *, atmosphere_arg: str) -> list[str]:
    a: list[str] = ["-E", _plain(p["energy"]), "-p", str(p["pdg"])]
    if c8["hadron_model"] is not None:
        a += ["-M", str(c8["hadron_model"])]
    if c8["transition_gev"] is not None:
        a += ["-T", _plain(c8["transition_gev"])]
    a += [
        "-z",
        _plain(p["zenith"]),
        "-a",
        _plain(p["azimuth"]),
        "-s",
        str(p["seed"]),
        "-N",
        str(p["block_size"]),
        "--atmosphere",
        atmosphere_arg,
        "--observation-level",
        _plain(p["obs_m"]),
        "--magnetic-field",
        _plain(p["b_ut"][0]),
        _plain(p["b_ut"][1]),
        "--arrang",
        _plain(p["arrang"]),
    ]
    if p["smode"] == "fixed_height":
        a += [
            "--injection-height",
            _plain(p["start"]["height_m"]),
            "--force-interaction",
        ]
    elif p["smode"] == "fixed_depth":
        injection = p.get("c8_injection_m")
        if injection is None:
            injection = p["start"]["height_m"]
        a += ["--injection-height", _plain(injection)]
    else:
        a += ["--injection-height", _plain(C8_PRODUCTION_INJECTION_M)]
    a += [
        "--emcut",
        _plain(c8["emcut"]),
        "--mucut",
        _plain(c8["mucut"]),
        "--hadcut",
        _plain(c8["hadcut"]),
    ]
    if c8["max_deflection_angle"] is not None:
        a += ["--max-deflection-angle", _plain(c8["max_deflection_angle"])]
    a += [
        "--cher-obs-radius",
        _plain(p["tel_r"]),
        "--cher-obs-z",
        _plain(p["tel_z"]),
        "--cher-obs-x",
        *[_plain(x) for x in p["xs"]],
    ]
    if any(y != 0 for y in p["ys"]):
        a += ["--cher-obs-y", *[_plain(y) for y in p["ys"]]]
    a += [
        "--cher-wlmin",
        _plain(c8["cher_wlmin"]),
        "--cher-wlmax",
        _plain(c8["cher_wlmax"]),
        "--cher-bunch",
        _plain(c8["cher_bunch"]),
        "--cher-refraction",
        "true" if c8["cher_refraction"] else "false",
        "--cher-scatter-n",
        str(p["reuse_n"]),
        "--cher-scatter-x",
        _plain(p["reuse_r"]),
    ]
    if c8["cher_max_bunches"] is not None:
        a += ["--cher-max-bunches", str(int(c8["cher_max_bunches"]))]
    a += ["-f", C8_OUT_NAME]
    return a


# ---- block assembly -----------------------------------------------------------------
def build_block(
    case: dict, code: str, block: int, *, resolved: dict | None = None
) -> BlockInputs:
    """Inputs (C7 card or C8 argv) of one seed block; ``code`` is c7, c7-generic, c7-opt or c8."""
    family = "c8" if code == "c8" else "c7" if code.startswith("c7") else None
    if family is None:
        raise ConfigError(f"unknown code {code!r}")
    validate_case(case)
    if case.get("kind") != "shower":
        raise ConfigError("only shower cases have block inputs")
    n_blocks(int(case["showers"]), int(case["block_size"]))
    if not 0 <= block < n_blocks(int(case["showers"]), int(case["block_size"])):
        raise ConfigError(f"block {block} outside the case ({case['showers']} showers)")
    p = _base(case, block, family, resolved)
    p.update(_site_heights(p))
    _check_match(p)
    record: list[dict] = []
    if p["res"]["mode"] == "site":
        atm_source, atm_name = p["res"]["atmosphere_path"], C7_ATMOFILE_SITE
        atm_c8 = C8_ATMOSPHERE_SITE
    else:
        atm_source, atm_name = (
            None,
            C7_ATMOFILE_LEGACY,
        )  # host file resolved by the caller
        atm_c8 = C8_ATMOSPHERE_IMAGE
    out = BlockInputs(
        family=family,
        case_id=case["id"],
        block=block,
        seed=p["seed"],
        shower_ids=shower_ids(block, p["block_size"]),
        binary=C7_BINARY if family == "c7" else C8_BINARY,
        start_mode=p["smode"],
        resolved_needed=p["res"]["mode"] == "site",
        c7_start_height_m=p.get("c7_start_m"),
        c8_injection_height_m=p.get("c8_injection_m"),
        atmosphere_mode=p["res"]["mode"],
        atmosphere_source=atm_source,
        atmosphere_name=atm_name
        if family == "c7"
        else (C8_ATMOSPHERE_SITE if p["res"]["mode"] == "site" else None),
        time_shift_ns=_time_shift_ns(p) if family == "c7" else 0.0,
    )
    if family == "c7":
        c7 = _c7_params(p, case.get("overrides", {}), record)
        if c7["impact_correction"] not in ("on", "off"):
            raise ConfigError("c7 impact_correction must be on or off")
        out.card = render_c7_card(p, c7, atmofile=atm_name)
        out.card_name = C7_CARD_NAME
    else:
        c8 = _c8_params(p, case.get("overrides", {}), record)
        out.argv = render_c8_argv(p, c8, atmosphere_arg=atm_c8)
    out.overrides = record
    return out


# ---- CLI ----------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="c8val cards", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--case", required=True, help="case file or case id")
    ap.add_argument("--code", required=True, choices=["c7", "c8"])
    ap.add_argument("--block", required=True, type=int)
    ap.add_argument(
        "--cases-root", default=None, help="directory searched for case ids"
    )
    ap.add_argument(
        "--resolved-inputs", default=None, help="resolved-inputs.json (site mode)"
    )
    args = ap.parse_args(argv)
    root = (
        Path(args.cases_root)
        if args.cases_root
        else Path(__file__).resolve().parents[2] / "cases"
    )
    try:
        case = load_case(find_case(args.case, root))
        resolved = (
            json.loads(Path(args.resolved_inputs).read_text())
            if args.resolved_inputs
            else None
        )
        block = build_block(case, args.code, args.block, resolved=resolved)
    except UnmatchedConfig as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 3
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if block.card is not None:
        print(block.card, end="")
    else:
        print(shlex.join([block.binary, *block.argv]))
    for rec in block.overrides:
        print(f"override: {rec}", file=sys.stderr)
    return 0
