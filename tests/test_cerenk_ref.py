"""CERENK sub-step reference. Expected values are evaluated from the closed-form expressions
given in the comments (CERENK line numbers from corsika7/src/corsika.F):

  beta  = sqrt(1 - (m/E)^2)                      (77088)
  cos   = 1 / (beta n)                           (77350, CTHETA)
  sin2  = 1 - cos^2
  PHOTCT = CYIELD Z^2 STEPCR (1 - 1/(beta n)^2)  (77102)
  MSTEPC = trunc(PHOTCT / CERSIZ + 1)            (77103)
  PHOTCM = CYIELD Z^2 (STEPCR/MSTEPC) sin2       (77352)
  z_k = z0 + (k - 1/2) (z1 - z0)/MSTEPC          (77220-77230, ZEM)
  t_k = t0 + (k - 1/2) (t1 - t0)/MSTEPC          (TEMIS)
"""

import math
from pathlib import Path

import pytest

from corsika8_validation.cerenk_ref import (
    ReferenceConfig,
    cyield_per_cm,
    emission_direction,
    emit_segment,
    loglinear_index,
)
from corsika8_validation.segments import Segment, read_segment_table
from corsika8_validation.synthetic import index_of_refraction, make_synthetic

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "segments"
ELECTRON_MASS = 0.000511
MUON_MASS = 0.105658


def _seg(e0, e1, mass, charge, n0, n1, z0, z1, path, pdg=11, t1=1.0):
    return Segment(
        event_id=1,
        track_id=1,
        segment=0,
        pdg=pdg,
        charge=charge,
        mass_gev=mass,
        x0=0.0,
        y0=0.0,
        z0=z0,
        x1=0.0,
        y1=0.0,
        z1=z1,
        ux=0.0,
        uy=0.0,
        uz=-1.0,
        e0=e0,
        e1=e1,
        t0=0.0,
        t1=t1,
        path_length=path,
        weight=1.0,
        n0=n0,
        n1=n1,
        flags=4,
    )


def _beta(e, m):
    return math.sqrt(1.0 - (m / e) ** 2)


def test_cyield_formula_hand_value():
    # 2 pi alpha (1/240 nm - 1/1000 nm), in 1/cm with alpha = 1/137.0359991
    expected = 2.0 * math.pi / 137.0359991 * (1.0 / 240e-7 - 1.0 / 1000e-7)
    assert cyield_per_cm(240.0, 1000.0) == pytest.approx(expected, rel=1e-12)
    assert cyield_per_cm(240.0, 1000.0) == pytest.approx(1451.936, rel=1e-6)


def test_hand_case_vertical_three_substeps_loopfl1():
    # E = 1 GeV e-, n = 1.0003 at both ends, CYIELD 100/cm, CERSIZ 1, STEPCR 50 cm
    seg = _seg(1.0, 1.0, ELECTRON_MASS, -1, 1.0003, 1.0003, 3000.0, 2999.5, 0.5)
    res = emit_segment(seg, ReferenceConfig(cersiz=1.0, cyield_per_cm=100.0))
    beta = _beta(1.0, ELECTRON_MASS)
    cos = 1.0 / (beta * 1.0003)
    sin2 = 1.0 - cos * cos
    photct = 100.0 * 50.0 * sin2
    assert math.trunc(photct / 1.0 + 1.0) == 3
    assert res.substeps == 3
    assert res.loopfl == 1  # bracket is exactly 2 for constant n and beta
    assert len(res.bunches) == 3
    for k, b in enumerate(res.bunches, start=1):
        assert b.substep == k
        assert b.cos_cone == pytest.approx(cos, rel=1e-12)
        assert b.photons == pytest.approx(100.0 * (50.0 / 3.0) * sin2, rel=1e-12)
        assert b.z == pytest.approx(3000.0 - (k - 0.5) * 0.5 / 3.0, rel=1e-12)
        assert b.t == pytest.approx(
            (k - 0.5) / 3.0, rel=1e-12
        )  # ns, TBEG = 0, TEND = 1 ns
        assert b.x == pytest.approx(0.0) and b.y == pytest.approx(0.0)
    # numeric values for the record (formula above, double precision)
    assert res.bunches[0].cos_cone == pytest.approx(0.9997002204943775, rel=1e-12)
    assert res.bunches[0].photons == pytest.approx(0.9991152391551607, rel=1e-12)


def test_below_threshold_track_has_no_substeps():
    # E = 10 MeV e-: beta n < 1 at both ends (CERENK EXIT1)
    seg = _seg(0.01, 0.01, ELECTRON_MASS, -1, 1.0003, 1.0003, 3000.0, 2999.5, 0.5)
    res = emit_segment(seg, ReferenceConfig(cersiz=1.0, cyield_per_cm=100.0))
    assert res.substeps == 0 and res.bunches == []
    assert res.status == "below_threshold"


def test_single_substep_uses_midpoint_loopfl0():
    # PHOTCT = 100 * 0.5 * sin2 ~ 0.03 < CERSIZ: MSTEPC = 1, PHOTCM = PHOTCT
    seg = _seg(1.0, 1.0, ELECTRON_MASS, -1, 1.0003, 1.0003, 3000.0, 2999.995, 0.005)
    res = emit_segment(seg, ReferenceConfig(cersiz=5.0, cyield_per_cm=100.0))
    beta = _beta(1.0, ELECTRON_MASS)
    cos = 1.0 / (beta * 1.0003)
    sin2 = 1.0 - cos * cos
    assert res.substeps == 1 and res.loopfl == 0
    assert len(res.bunches) == 1
    b = res.bunches[0]
    assert b.photons == pytest.approx(100.0 * 0.5 * sin2, rel=1e-12)
    assert b.cos_cone == pytest.approx(cos, rel=1e-12)
    assert b.z == pytest.approx(2999.9975)  # midpoint
    assert b.t == pytest.approx(0.5)


def test_threshold_crossing_inside_segment_loopfl2():
    # mu-, E 10 -> 3 GeV, n = 1.0003. Threshold: E_th = m / sqrt(n^2 - 1) = 4.313 GeV.
    # Sub-step energies E_k = 10 + (3 - 10)(k - 1/2)/3 = 8.833, 6.5, 4.167 GeV.
    # Only k = 1, 2 have beta n > 1. CERSIZ 1 gives MSTEPC = 3. The end point at 3 GeV is
    # below threshold, so loop case 1 (both ends above threshold) is refused; constant n
    # passes the case-2 test, so CERENK uses case 2 (log(n-1) interpolation, energy linear).
    seg = _seg(10.0, 3.0, MUON_MASS, -1, 1.0003, 1.0003, 3000.0, 2999.5, 0.5, pdg=13)
    res = emit_segment(seg, ReferenceConfig(cersiz=1.0, cyield_per_cm=100.0))
    assert res.substeps == 3
    assert res.loopfl == 2
    assert [b.substep for b in res.bunches] == [1, 2]
    for b in res.bunches:
        e_k = 10.0 + (3.0 - 10.0) * (b.substep - 0.5) / 3.0
        cos = 1.0 / (_beta(e_k, MUON_MASS) * 1.0003)
        assert b.cos_cone == pytest.approx(cos, rel=1e-12)
        sin2 = 1.0 - cos * cos
        # photons = CYIELD Z^2 PSTEP sin2 with PSTEP = STEPCR / MSTEPC = 50/3 cm
        assert b.photons == pytest.approx(100.0 * (50.0 / 3.0) * sin2, rel=1e-12)


def test_direction_has_cone_angle_for_any_azimuth():
    umean, vmean, wmean = 0.6, 0.0, 0.8  # unit mean direction (W cosine to -z)
    cos = 0.9
    for phi in (0.0, 0.7, 2.0, 3.5, 5.9):
        u, v, w = emission_direction(umean, vmean, wmean, cos, phi)
        assert u * u + v * v + w * w == pytest.approx(1.0, abs=1e-12)
        assert u * umean + v * vmean + w * wmean == pytest.approx(cos, abs=1e-12)


def test_direction_has_cone_angle_for_general_tilt_and_azimuth():
    umean, vmean = 0.3, -0.4
    wmean = math.sqrt(1 - umean**2 - vmean**2)
    cos = 0.97
    for phi in (0.1, 1.9, 4.4):
        u, v, w = emission_direction(umean, vmean, wmean, cos, phi)
        assert u * umean + v * vmean + w * wmean == pytest.approx(cos, abs=1e-12)


def test_vertical_branch_direction():
    u, v, w = emission_direction(0.0, 0.0, 1.0, 0.9, 0.3)
    assert w == pytest.approx(0.9)
    assert math.hypot(u, v) == pytest.approx(math.sqrt(1 - 0.81))


def test_flag_two_segment_is_refused():
    seg = _seg(1.0, 1.0, ELECTRON_MASS, -1, math.nan, math.nan, 3000.0, 2999.5, 0.5)
    seg.flags = 2
    with pytest.raises(ValueError, match="flag 2"):
        emit_segment(seg)


def test_index_default_is_log_linear_between_end_points():
    seg = _seg(1.0, 1.0, ELECTRON_MASS, -1, 1.0002, 1.0004, 2000.0, 1000.0, 1000.0)
    f = loglinear_index(seg)
    assert f(2000.0) == pytest.approx(1.0002)
    assert f(1000.0) == pytest.approx(1.0004)
    mid = 1.0 + math.sqrt(0.0002 * 0.0004)
    assert f(1500.0) == pytest.approx(mid, rel=1e-12)


def test_synthetic_substeps_agree_with_exact_exponential_index():
    segments, _ = make_synthetic()
    cfg = ReferenceConfig()
    for seg in segments[:6]:
        default = emit_segment(seg, cfg)
        exact = emit_segment(
            seg, cfg, refractive_index=lambda z: index_of_refraction(z)
        )
        assert default.substeps == exact.substeps
        assert default.loopfl == exact.loopfl
        assert len(default.bunches) == len(exact.bunches)
        for a, b in zip(default.bunches, exact.bunches):
            assert a.cos_cone == pytest.approx(b.cos_cone, rel=1e-10)


def test_synthetic_threshold_crossing_emits_only_part_of_substeps():
    segments, _ = make_synthetic()
    crossing = [
        s for s in segments if s.pdg == 2212 and s.track_id == 1 and s.segment == 1
    ]
    assert crossing, "synthetic proton crossing segment missing"
    seg = crossing[0]
    res = emit_segment(seg, ReferenceConfig())
    assert res.substeps > 1
    assert 0 < len(res.bunches) < res.substeps


def test_synthetic_below_threshold_track_is_empty():
    segments, _ = make_synthetic()
    low = [s for s in segments if s.event_id == 1 and s.track_id == 5]
    for seg in low:
        res = emit_segment(seg, ReferenceConfig())
        assert res.substeps == 0 and res.bunches == []


def test_bent_segment_path_exceeds_chord_and_still_emits():
    segments, _ = make_synthetic()
    bent = next(
        s for s in segments if s.event_id == 1 and s.track_id == 4 and s.segment == 0
    )
    assert bent.path_length - bent.chord_length > 1e-3
    res = emit_segment(bent, ReferenceConfig())
    assert res.substeps > 1 and len(res.bunches) == res.substeps


def test_angle_cut_removes_bunches_and_counts_ambiguity():
    seg = _seg(1.0, 1.0, ELECTRON_MASS, -1, 1.0003, 1.0003, 3000.0, 2999.5, 0.5)
    res = emit_segment(
        seg, ReferenceConfig(cersiz=1.0, cyield_per_cm=100.0, wemis_min=0.9999)
    )
    assert res.bunches == []
    assert res.cut_ambiguous == 0


def test_fixture_segments_read_and_emit():
    segments, meta = read_segment_table(FIXTURES / "synthetic.csv")
    assert meta["schema"] == "c8val-segments"
    for seg in segments:
        emit_segment(seg, ReferenceConfig())
