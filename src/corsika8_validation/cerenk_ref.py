"""Independent Python reference of the CORSIKA7 CERENK sub-step emission (CTA flat build).

Source: corsika7/src/corsika.F, SUBROUTINE CERENK (line numbers below refer to that file).
Build assumptions (corsika7-config/config/78050/config_epos_urqmd_flat.h): __ATMEXT__ = 1,
__CERENKOV__ = 1, __IACT__ = 1; __CERWLEN__, __CURVED__, __CEFFIC__ and __UPWARD__ are not
defined. CTA cards: ATMOSPHERE 99 Y (IATMOX = 99, so ETA1 = REFIDX(z)), CERSIZ 5,
CWAVLG 240 1000, no CERATA (atmospheric absorption off), no thinning.

Conventions: CERENK works internally in cm and s; this module converts m, ns in and out.
Directions: CORSIKA frame (U, V, W) with W the cosine to -z; the segment table stores
(ux, uy, uz) = (U, V, -W).

Refractive index. CERENK needs n at the two ends (ETA1I, ETA1E), at the midpoint (ETA1M)
and, for LOOPFL 3, at every sub-step altitude. The reference only has n0, n1 from the table.
Default: n - 1 is log-linear in altitude between the end points (exact for exponential
layers, close to REFIDX which interpolates log(n-1) in altitude). Pass `refractive_index`
(callable: altitude in m -> n) for an exact evaluation, e.g. the atmprof table.

Azimuth. The photon azimuth phi is random in CERENK. cos_cone = 1/BETAN does not depend on
phi, so it is the quantity to compare. cx, cy, cz are written for phi = 0 only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .segments import (
    FLAG_INDEX_UNAVAILABLE,
    GENERATOR,
    Bunch,
    Segment,
    read_segment_table,
    sha256_file,
    write_emission_table,
)

ALPHA_INV = 137.0359991  # C(50), corsika.F:6620
CM_PER_M = 100.0
NS_PER_S = 1e9
MIN_SIN2 = 1e-20  # SINPS2 clamp, corsika.F:77370 region
VERTICAL_SIN2 = 1e-12  # SINPS2 <= 1e-12 branch (vertical tracks)

IndexFunction = Callable[[float], float]


@dataclass(frozen=True)
class ReferenceConfig:
    cersiz: float = 5.0  # CERSIZ card
    wl_min_nm: float = 240.0  # CWAVLG
    wl_max_nm: float = 1000.0
    cyield_per_cm: float | None = None  # None: computed from the band (corsika.F:19874)
    wemis_min: float = (
        0.0  # C(29) angular cut on the photon (cosine to -z); "usually 0"
    )
    alpha_inv: float = ALPHA_INV


@dataclass
class SegmentEmission:
    event_id: int
    track_id: int
    segment: int
    substeps: int = 0  # MSTEPC
    loopfl: int | None = None  # CERENK case (0-3); None if not computed
    status: str = "below_threshold"
    cyield_per_cm: float = 0.0
    bunches: list[Bunch] = field(default_factory=list)
    cut_ambiguous: int = 0  # sub-steps whose angular cut depends on the azimuth


def cyield_per_cm(
    wl_min_nm: float, wl_max_nm: float, alpha_inv: float = ALPHA_INV
) -> float:
    """CYIELD = 2 pi alpha (1/lambda_min - 1/lambda_max) in 1/cm (corsika.F:19874)."""
    return (
        (wl_max_nm - wl_min_nm) / (wl_min_nm * wl_max_nm) * 2.0e7 * math.pi / alpha_inv
    )


def loglinear_index(segment: Segment) -> IndexFunction:
    """n(z) with log(n-1) linear in altitude between the end points (CERENK/REFIDX-like)."""
    a0 = segment.n0 - 1.0
    a1 = segment.n1 - 1.0
    z0 = segment.z0
    z1 = segment.z1

    def index(z_m: float) -> float:
        if z1 == z0:
            return segment.n0
        frac = (z_m - z0) / (z1 - z0)
        return 1.0 + a0 ** (1.0 - frac) * a1**frac

    return index


def emission_direction(
    umean: float, vmean: float, wmean: float, cos_cone: float, phi: float
) -> tuple[float, float, float]:
    """Photon direction (U, V, W) in the CORSIKA frame (W cosine to -z).

    Non-vertical branch: TC matrix of corsika.F:77390-77420 (TC11..TC33, STCP, STSP).
    Vertical branch (SINPS2 <= 1e-12): corsika.F:77380-77388.
    """
    sthet = math.sqrt((1.0 - cos_cone) * (1.0 + cos_cone))
    stcp = sthet * math.cos(phi)
    stsp = sthet * math.sin(phi)
    s2 = max(MIN_SIN2, umean * umean + vmean * vmean)
    if s2 <= VERTICAL_SIN2:
        w = cos_cone if wmean >= 0 else -cos_cone
        return stcp, stsp, w
    s = math.sqrt(s2)
    tc11 = vmean / s
    tc12 = umean * wmean / s
    tc13 = umean
    tc21 = -umean / s
    tc22 = vmean * wmean / s
    tc23 = vmean
    tc32 = -s
    tc33 = wmean
    u = tc11 * stcp + tc12 * stsp + tc13 * cos_cone
    v = tc21 * stcp + tc22 * stsp + tc23 * cos_cone
    w = tc32 * stsp + tc33 * cos_cone
    return u, v, w


def emit_segment(
    seg: Segment,
    config: ReferenceConfig | None = None,
    refractive_index: IndexFunction | None = None,
) -> SegmentEmission:
    """Sub-step emission of one segment, following CERENK step by step."""
    cfg = config or ReferenceConfig()
    if seg.flags & FLAG_INDEX_UNAVAILABLE:
        raise ValueError(
            f"segment {seg.key}: refractive index unavailable (flag 2), reference cannot run"
        )
    out = SegmentEmission(seg.event_id, seg.track_id, seg.segment)
    cyield = cfg.cyield_per_cm
    if cyield is None:
        cyield = cyield_per_cm(cfg.wl_min_nm, cfg.wl_max_nm, cfg.alpha_inv)
    out.cyield_per_cm = cyield

    # C7 units
    stepcr = seg.path_length * CM_PER_M  # cm
    xbeg, ybeg, zbeg = seg.x0 * CM_PER_M, seg.y0 * CM_PER_M, seg.z0 * CM_PER_M
    xend, yend, zend = seg.x1 * CM_PER_M, seg.y1 * CM_PER_M, seg.z1 * CM_PER_M
    tbeg, tend = seg.t0 / NS_PER_S, seg.t1 / NS_PER_S  # s
    ebeg, eend = seg.e0, seg.e1  # GeV, total energies
    amass = seg.mass_gev
    charge = float(seg.charge)
    umean, vmean = seg.ux, seg.uy
    wmean = -seg.uz  # cosine to -z (corsika.F:76880 argument list)
    eta1i, eta1e = seg.n0, seg.n1

    # direction cut (corsika.F:77080: IF WMEAN < C(29) .OR. STEPCR <= 0 RETURN)
    if wmean < cfg.wemis_min or stepcr <= 0:
        out.status = "angle_cut"
        return out

    index = refractive_index or loglinear_index(seg)

    betai = math.sqrt((1.0 - amass / ebeg) * (1.0 + amass / ebeg))  # corsika.F:77088
    betae = math.sqrt((1.0 - amass / eend) * (1.0 + amass / eend))
    # EXIT1 (corsika.F:77120): both end points below threshold
    if betai * eta1i < 1.0 and betae * eta1e < 1.0:
        return out
    betam = math.sqrt(1.0 - (amass * 2.0 / (ebeg + eend)) ** 2)  # corsika.F:77135
    zmid = 0.5 * (zbeg + zend)
    eta1m = index(zmid / CM_PER_M)  # ETA1M = REFIDX(0.5 (ZBEG+ZEND))
    if min(eta1i, eta1e, eta1m) <= 1.0:
        raise ValueError(
            f"segment {seg.key}: refractive index must exceed 1 for the CERENK logic"
        )

    bemx = max(betae * eta1e, betai * eta1i)  # corsika.F:77140
    cintens = cyield * charge * charge
    photct = cintens * stepcr * (1.0 - 1.0 / bemx**2)
    # MSTEPC = PHOTCT/CERSIZ + 1 (Fortran truncation of the double result)
    mstepc = math.trunc(photct / cfg.cersiz + 1.0)
    if mstepc < 1:
        return out
    out.substeps = mstepc

    # loop case (corsika.F:77231-77300)
    if mstepc == 1:
        loopfl = 0
    elif (
        betae * eta1e > 1.0
        and betai * eta1i > 1.0
        and betam * eta1m > 1.0
        and abs(
            (2.0 - 1.0 / (betai * eta1i) ** 2 - 1.0 / (betae * eta1e) ** 2)
            / (1.0 - 1.0 / (betam * eta1m) ** 2)
            - 2.0
        )
        < 2.0e-3 * wmean
    ):
        loopfl = 1
    elif (
        zbeg**2 * abs((eta1i - 1.0) * (eta1e - 1.0) / (eta1m - 1.0) ** 2 - 1.0)
        < (10.0 * abs(wmean)) ** 2
    ):
        loopfl = 2
    else:
        loopfl = 3
    out.loopfl = loopfl

    pstep = stepcr / mstepc  # PSTEP
    xstep = (xend - xbeg) / mstepc
    ystep = (yend - ybeg) / mstepc
    zstep = (zend - zbeg) / mstepc
    tstep = (tend - tbeg) / mstepc
    dbetan = (betae * eta1e - betai * eta1i) / stepcr
    betani = betai * eta1i
    dedpl = (eend - ebeg) / stepcr
    etali = math.log(eta1i - 1.0) if loopfl == 2 else 0.0
    detal = (math.log(eta1e - 1.0) - etali) / stepcr if loopfl == 2 else 0.0

    out.status = "emitting"
    for k in range(1, mstepc + 1):
        pathl = (k - 0.5) * pstep  # PATHL after the increment at ISTC = k
        if loopfl == 1:
            betan = betani + dbetan * pathl
        elif loopfl == 0:
            betan = betam * eta1m
        elif loopfl == 2:
            eta = 1.0 + math.exp(etali + detal * pathl)
            ener = ebeg + dedpl * pathl
            beta = math.sqrt((1.0 - amass / ener) * (1.0 + amass / ener))
            betan = beta * eta
        else:
            zem = zbeg + (k - 0.5) * zstep
            eta = index(zem / CM_PER_M)
            ener = ebeg + dedpl * pathl
            beta = math.sqrt((1.0 - amass / ener) * (1.0 + amass / ener))
            betan = beta * eta

        cos_cone = 1.0 / betan
        sthet2 = (1.0 - cos_cone) * (1.0 + cos_cone)
        if cos_cone > 1.0 or sthet2 <= 0.0:
            continue  # below threshold for this sub-step

        photcm = cintens * pstep * sthet2  # PHOTCM
        xem = xbeg + (k - 0.5) * xstep
        yem = ybeg + (k - 0.5) * ystep
        zem = zbeg + (k - 0.5) * zstep
        temis = tbeg + (k - 0.5) * tstep  # s

        # angular cut on the photon, C(29) (corsika.F:77463)
        u0, v0, w0 = emission_direction(umean, vmean, wmean, cos_cone, 0.0)
        w_lo, w_hi = _wemis_range(umean, vmean, wmean, cos_cone)
        if (w_lo < cfg.wemis_min) != (w_hi < cfg.wemis_min):
            out.cut_ambiguous += 1
        if w0 < cfg.wemis_min:
            continue
        w0 = min(1.0, w0)

        out.bunches.append(
            Bunch(
                event_id=seg.event_id,
                track_id=seg.track_id,
                segment=seg.segment,
                substep=k,
                photons=photcm,
                x=xem / CM_PER_M,
                y=yem / CM_PER_M,
                z=zem / CM_PER_M,
                t=temis * NS_PER_S,
                cx=u0,
                cy=v0,
                cz=-w0,
                cos_cone=cos_cone,
            )
        )
    if not out.bunches:
        out.status = "no_bunches"
    return out


def _wemis_range(
    umean: float, vmean: float, wmean: float, cos_cone: float
) -> tuple[float, float]:
    """Range of WEMIS over the azimuth (WEMIS = W cos - S sin(theta) sin(phi))."""
    s2 = max(MIN_SIN2, umean * umean + vmean * vmean)
    if s2 <= VERTICAL_SIN2:
        w = cos_cone if wmean >= 0 else -cos_cone
        return w, w
    sthet = math.sqrt((1.0 - cos_cone) * (1.0 + cos_cone))
    half = math.sqrt(s2) * sthet
    centre = wmean * cos_cone
    return centre - half, centre + half


def emit_segments(
    segments: Sequence[Segment],
    config: ReferenceConfig | None = None,
) -> tuple[list[Bunch], list[SegmentEmission]]:
    cfg = config or ReferenceConfig()
    bunches: list[Bunch] = []
    results: list[SegmentEmission] = []
    for seg in segments:
        res = emit_segment(seg, cfg)
        results.append(res)
        bunches.extend(res.bunches)
    return bunches, results


def write_reference(
    segments_csv: str | Path,
    out_csv: str | Path,
    config: ReferenceConfig | None = None,
) -> dict[str, Any]:
    """Emit the reference for a segment table and write `<out>.csv` plus sidecar."""
    cfg = config or ReferenceConfig()
    segments, seg_meta = read_segment_table(segments_csv)
    bunches, results = emit_segments(segments, cfg)
    cyield = cfg.cyield_per_cm
    if cyield is None:
        cyield = cyield_per_cm(cfg.wl_min_nm, cfg.wl_max_nm, cfg.alpha_inv)
    info = [
        {
            "event_id": r.event_id,
            "track_id": r.track_id,
            "segment": r.segment,
            "substeps": r.substeps,
            "loopfl": r.loopfl,
            "status": r.status,
            "cyield_per_cm": cyield,
            "cut_ambiguous": r.cut_ambiguous,
        }
        for r in results
    ]
    extra = {
        "generator": GENERATOR,
        "source": {
            "file": str(segments_csv),
            "sha256": sha256_file(segments_csv),
            "segment_generator": seg_meta.get("generator"),
        },
        "cerenk": {
            "reference": "python cerenk_ref (CERENK sub-step logic, corsika.F 77040-77520)",
            "cersiz": cfg.cersiz,
            "wl_band_nm": [cfg.wl_min_nm, cfg.wl_max_nm],
            "cyield_per_cm": cyield,
            "wemis_min": cfg.wemis_min,
            "index": "log-linear in altitude between segment end points",
            "azimuth": "phi = 0; cx, cy, cz not comparable, cos_cone is",
        },
    }
    write_emission_table(out_csv, bunches, info, extra_meta=extra)
    return {
        "segments": len(segments),
        "emitting_segments": sum(1 for r in results if r.bunches),
        "bunches": len(bunches),
        "out": str(out_csv),
    }
