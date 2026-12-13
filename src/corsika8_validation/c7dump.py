"""CORSIKA7 CERENK track/bunch dump (patches/c7-cerenk-dump.patch): parser and converter.

Dump units: cm, s, GeV; z altitude a.s.l.; wmean/wemis are cosines to -z (downward positive).
Lines: T (one CERENK step), B (one sub-step bunch, before refraction), C (after RAYBND).
Converter output: segment table (m, ns, GeV, z-up directions, n = eta1) and the recorded
emission table (one row per B line).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .segments import (
    FLAG_END_DIRECTIONS_UNAVAILABLE,
    FRAME_C7_TRACKING,
    GENERATOR,
    OBSERVATION_LEVEL_M,
    Bunch,
    Segment,
    file_record,
    make_meta,
    write_emission_table,
    write_segment_table,
)

C7_REVISION = "911998f6"
CM_TO_M = 0.01
S_TO_NS = 1e9
POSITION_TOL_CM = 1e-4
MAX_COS_CHECK = 1e-6
TIME_ZERO_TEXT = (
    "C7 step clock (TBEG, TEND as recorded, s to ns); FIXCHI shift not applied"
)

# (name, mass GeV, pdg for negative charge, pdg for positive charge)
_PARTICLES = (
    ("electron", 0.000511, 11, -11),
    ("muon", 0.10566, 13, -13),
    ("pion", 0.13957, -211, 211),
    ("kaon", 0.49368, -321, 321),
    ("proton", 0.93827, -2212, 2212),
)

_T_COUNT = 24  # numbers after the tag: id + 23
_B_COUNT = 11  # numbers after the tag: id, istc + 9
_C_COUNT = 8  # numbers after the tag: id, istc + 6


class C7DumpError(ValueError):
    """Malformed C7 dump."""


@dataclass
class C7Bunch:
    istc: int
    photcm: float
    xemis: float
    yemis: float
    zemis: float
    temis: float
    uemis2: float
    vemis2: float
    wemis: float
    betan: float


@dataclass
class C7Arrival:
    istc: int
    cartim: float
    xcer: float
    ycer: float
    uemis: float
    vemis: float
    wemis: float


@dataclass
class C7Step:
    id: int
    stepcr: float
    umean: float
    vmean: float
    wmean: float
    ebeg: float
    eend: float
    xbeg: float
    ybeg: float
    zbeg: float
    xend: float
    yend: float
    zend: float
    tbeg: float
    tend: float
    amass: float
    charge: float
    wtthin: float
    eta1i: float
    eta1e: float
    cyield: float
    cersiz: float
    mstepc: int
    loopfl: int
    bunches: list[C7Bunch] = field(default_factory=list)
    arrivals: list[C7Arrival] = field(default_factory=list)


@dataclass
class C7Dump:
    path: str
    sha256: str
    steps: list[C7Step]


def pdg_from_mass_charge(mass_gev: float, charge: float) -> tuple[int, str | None]:
    """PDG code from mass (1e-3 relative match) and charge sign; (0, warning) if unknown."""
    if charge != 0:
        for _name, mass, pdg_neg, pdg_pos in _PARTICLES:
            if abs(mass_gev - mass) <= 1e-3 * mass:
                return (pdg_neg if charge < 0 else pdg_pos), None
    return (
        0,
        f"unknown particle (mass {mass_gev!r} GeV, charge {charge!r}): pdg set to 0",
    )


def _numbers(
    parts: list[str], count: int, lineno: int, name: str, tag: str
) -> list[float]:
    if len(parts) - 1 != count:
        raise C7DumpError(
            f"{name}:{lineno}: {tag} line has {len(parts) - 1} fields, expected {count}"
        )
    try:
        return [float(p) for p in parts[1:]]
    except ValueError as exc:
        raise C7DumpError(f"{name}:{lineno}: non-numeric field in {tag} line") from exc


def _integer(value: float, name: str, lineno: int, label: str) -> int:
    if not value.is_integer():
        raise C7DumpError(f"{name}:{lineno}: {label} must be an integer, got {value!r}")
    return int(value)


def parse_c7_dump_text(
    text: str, name: str = "<dump>", sha256: str | None = None
) -> C7Dump:
    """Parse T, B and C lines. B and C lines must follow the T line of the same id."""
    steps: list[C7Step] = []
    current: C7Step | None = None
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "T":
            v = _numbers(parts, _T_COUNT, lineno, name, "T")
            step = C7Step(
                id=_integer(v[0], name, lineno, "T id"),
                stepcr=v[1],
                umean=v[2],
                vmean=v[3],
                wmean=v[4],
                ebeg=v[5],
                eend=v[6],
                xbeg=v[7],
                ybeg=v[8],
                zbeg=v[9],
                xend=v[10],
                yend=v[11],
                zend=v[12],
                tbeg=v[13],
                tend=v[14],
                amass=v[15],
                charge=v[16],
                wtthin=v[17],
                eta1i=v[18],
                eta1e=v[19],
                cyield=v[20],
                cersiz=v[21],
                mstepc=_integer(v[22], name, lineno, "mstepc"),
                loopfl=_integer(v[23], name, lineno, "loopfl"),
            )
            if any(s.id == step.id for s in steps):
                raise C7DumpError(f"{name}:{lineno}: duplicate T id {step.id}")
            steps.append(step)
            current = step
        elif tag == "B":
            v = _numbers(parts, _B_COUNT, lineno, name, "B")
            if current is None or _integer(v[0], name, lineno, "B id") != current.id:
                raise C7DumpError(f"{name}:{lineno}: B line without matching T line")
            current.bunches.append(
                C7Bunch(
                    istc=_integer(v[1], name, lineno, "istc"),
                    photcm=v[2],
                    xemis=v[3],
                    yemis=v[4],
                    zemis=v[5],
                    temis=v[6],
                    uemis2=v[7],
                    vemis2=v[8],
                    wemis=v[9],
                    betan=v[10],
                )
            )
        elif tag == "C":
            v = _numbers(parts, _C_COUNT, lineno, name, "C")
            if current is None or _integer(v[0], name, lineno, "C id") != current.id:
                raise C7DumpError(f"{name}:{lineno}: C line without matching T line")
            current.arrivals.append(
                C7Arrival(
                    istc=_integer(v[1], name, lineno, "istc"),
                    cartim=v[2],
                    xcer=v[3],
                    ycer=v[4],
                    uemis=v[5],
                    vemis=v[6],
                    wemis=v[7],
                )
            )
        else:
            raise C7DumpError(f"{name}:{lineno}: unknown tag {tag!r}")
    digest = sha256 or hashlib.sha256(text.encode()).hexdigest()
    return C7Dump(path=name, sha256=digest, steps=steps)


def parse_c7_dump(path: str | Path) -> C7Dump:
    data = Path(path).read_bytes()
    return parse_c7_dump_text(
        data.decode("utf-8", errors="replace"),
        name=str(path),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def _continues(prev: C7Step, step: C7Step) -> bool:
    """Same particle and the step starts where the previous one ended (interleaved CERENK
    calls of other particles break a chain; each break starts a new track)."""
    return (
        prev.amass == step.amass
        and prev.charge == step.charge
        and abs(prev.xend - step.xbeg) <= POSITION_TOL_CM
        and abs(prev.yend - step.ybeg) <= POSITION_TOL_CM
        and abs(prev.zend - step.zbeg) <= POSITION_TOL_CM
    )


@dataclass
class C7Conversion:
    segments: list[Segment]
    bunches: list[Bunch]
    segment_info: list[dict[str, Any]]
    segment_meta: dict[str, Any]
    emission_extra: dict[str, Any]
    warnings: list[str]


def convert_dump(
    dump: C7Dump,
    *,
    event_id: int = 1,
    c7_revision: str = C7_REVISION,
    observation_level_m: float = OBSERVATION_LEVEL_M,
    atmosphere: str | Path | None = None,
) -> C7Conversion:
    """Convert a parsed dump. Every T line becomes one segment; direction kept as recorded.

    Flag 1 is always set (end-point directions unavailable); n = eta1 (CORSIKA n = 1 + eta).
    Raises C7DumpError for B lines whose sub-step index is outside 1..mstepc.
    """
    segments: list[Segment] = []
    bunches: list[Bunch] = []
    info: list[dict[str, Any]] = []
    warns: list[str] = []
    max_dev = 0.0
    track_id = 0
    seg_index = 0
    prev: C7Step | None = None

    for step in dump.steps:
        if prev is not None and _continues(prev, step):
            seg_index += 1
        else:
            track_id += 1
            seg_index = 0
        prev = step
        if not step.stepcr > 0:
            raise C7DumpError(f"T id {step.id}: stepcr must be positive")
        pdg, warn = pdg_from_mass_charge(step.amass, step.charge)
        if warn:
            warns.append(f"T id {step.id}: {warn}")
        segments.append(
            Segment(
                event_id=event_id,
                track_id=track_id,
                segment=seg_index,
                pdg=pdg,
                charge=round(step.charge),
                mass_gev=step.amass,
                x0=step.xbeg * CM_TO_M,
                y0=step.ybeg * CM_TO_M,
                z0=step.zbeg * CM_TO_M,
                x1=step.xend * CM_TO_M,
                y1=step.yend * CM_TO_M,
                z1=step.zend * CM_TO_M,
                ux=step.umean,
                uy=step.vmean,
                uz=-step.wmean,
                e0=step.ebeg,
                e1=step.eend,
                t0=step.tbeg * S_TO_NS,
                t1=step.tend * S_TO_NS,
                path_length=step.stepcr * CM_TO_M,
                weight=step.wtthin,
                n0=step.eta1i,
                n1=step.eta1e,
                flags=FLAG_END_DIRECTIONS_UNAVAILABLE,
            )
        )
        mean = _unit((step.umean, step.vmean, -step.wmean))
        seen: set[int] = set()
        for b in step.bunches:
            if not 1 <= b.istc <= step.mstepc or b.istc in seen:
                raise C7DumpError(
                    f"T id {step.id}: B istc {b.istc} outside 1..{step.mstepc} or repeated"
                )
            seen.add(b.istc)
            photon = (b.uemis2, b.vemis2, -b.wemis)
            pn = _unit(photon)
            cos_cone = pn[0] * mean[0] + pn[1] * mean[1] + pn[2] * mean[2]
            max_dev = max(max_dev, abs(cos_cone - 1.0 / b.betan))
            bunches.append(
                Bunch(
                    event_id=event_id,
                    track_id=track_id,
                    segment=seg_index,
                    substep=b.istc,
                    photons=b.photcm,
                    x=b.xemis * CM_TO_M,
                    y=b.yemis * CM_TO_M,
                    z=b.zemis * CM_TO_M,
                    t=b.temis * S_TO_NS,
                    cx=photon[0],
                    cy=photon[1],
                    cz=photon[2],
                    cos_cone=cos_cone,
                )
            )
        info.append(
            {
                "event_id": event_id,
                "track_id": track_id,
                "segment": seg_index,
                "substeps": step.mstepc,
                "loopfl": step.loopfl,
                "cyield_per_cm": step.cyield,
                "cersiz": step.cersiz,
            }
        )

    if max_dev > MAX_COS_CHECK:
        warns.append(
            f"max |cos_cone - 1/betan| = {max_dev:.3e} exceeds {MAX_COS_CHECK:.0e}"
        )

    if atmosphere is None:
        atm = {
            "file": None,
            "sha256": None,
            "description": "not recorded; CTA cards use IACT ATMOFILE atmprof1.dat",
        }
    else:
        atm = dict(file_record(atmosphere))
        atm["description"] = "atmosphere file given to convert-c7"
    source = {"file": dump.path, "sha256": dump.sha256, "code_revision": c7_revision}
    meta = make_meta(
        generator=GENERATOR,
        source=source,
        atmosphere=atm,
        time_zero=TIME_ZERO_TEXT,
        observation_level_m=observation_level_m,
        frame=FRAME_C7_TRACKING,
    )
    extra = {
        "source": source,
        "checks": {"max_abs_cos_cone_minus_inv_betan": max_dev},
        "photons_definition": "PHOTCM as written by the B line (no thinning weight)",
    }
    return C7Conversion(segments, bunches, info, meta, extra, warns)


def convert_dump_to_dir(
    dump_path: str | Path,
    out_dir: str | Path,
    *,
    event_id: int = 1,
    c7_revision: str = C7_REVISION,
    atmosphere: str | Path | None = None,
    observation_level_m: float = OBSERVATION_LEVEL_M,
) -> tuple[list[Path], list[str]]:
    """Write `segments.csv` (+ meta) and `emission-c7.csv` (+ meta) into out_dir."""
    dump = parse_c7_dump(dump_path)
    conv = convert_dump(
        dump,
        event_id=event_id,
        c7_revision=c7_revision,
        observation_level_m=observation_level_m,
        atmosphere=atmosphere,
    )
    out = Path(out_dir)
    seg_path = out / "segments.csv"
    em_path = out / "emission-c7.csv"
    write_segment_table(seg_path, conv.segments, conv.segment_meta)
    write_emission_table(
        em_path, conv.bunches, conv.segment_info, extra_meta=conv.emission_extra
    )
    return [seg_path, em_path], conv.warnings
