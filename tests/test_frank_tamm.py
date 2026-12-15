"""Unit tests for the analytic Frank-Tamm yield and threshold (synthetic inputs only)."""

from __future__ import annotations

import math

import pytest

from corsika8_validation import frank_tamm as ft
from corsika8_validation.cerenk_ref import cyield_per_cm


def test_yield_matches_cerenk_ref_constant():
    # 2 pi alpha (1/l1 - 1/l2) in 1/cm (cerenk_ref, corsika.F:19874) times 100 cm/m
    per_m = ft.dndx_per_m(1.0, 1.0 + 1e-12, 1)
    s2 = ft.sin2_theta_c(1.0, 1.0 + 1e-12)
    assert per_m / s2 == pytest.approx(100.0 * cyield_per_cm(240.0, 1000.0), rel=1e-9)


def test_yield_is_zero_below_threshold():
    assert ft.dndx_per_m(0.99, 1.0003) == 0.0
    assert ft.sin2_theta_c(0.99, 1.0003) < 0


def test_yield_scales_with_charge_squared():
    a = ft.dndx_per_m(0.999, 1.0003, 1)
    b = ft.dndx_per_m(0.999, 1.0003, 2)
    assert b == pytest.approx(4.0 * a)


def test_cherenkov_angle_and_threshold_are_consistent():
    n = 1.0003
    e_th = ft.threshold_energy_gev(ft.MASS_GEV["mu"], n)
    beta = ft.beta_from_energy(e_th, ft.MASS_GEV["mu"])
    assert beta * n == pytest.approx(1.0, rel=1e-12)
    assert ft.cos_theta_c(beta, n) == pytest.approx(1.0, rel=1e-12)


def test_threshold_energy_ordering_and_height_trend():
    n_low, n_high = 1.00030, 1.00002  # low altitude has larger n
    for name in ("e", "mu", "p"):
        m = ft.MASS_GEV[name]
        assert ft.threshold_energy_gev(m, n_low) < ft.threshold_energy_gev(m, n_high)
    m = ft.MASS_GEV["mu"]
    assert ft.threshold_energy_gev(m, n_low) > m


def test_integrated_yield_equals_per_metre_for_constant_conditions():
    n = 1.00025
    e = 20.0
    m = ft.MASS_GEV["mu"]
    beta = ft.beta_from_energy(e, m)
    per_m = ft.dndx_per_m(beta, n)
    got = ft.integrate_yield(e, e, m, 2000.0, 2000.0 - 0.5, 0.5, lambda z: n)
    assert got == pytest.approx(0.5 * per_m, rel=1e-12)


def test_integrated_yield_zero_for_empty_path_and_below_threshold():
    assert ft.yield_per_segment(5, 5, 0.105, 2000, 1999, 0.0, 1.0003, 1.0003) == 0.0
    assert ft.yield_per_segment(0.2, 0.2, 0.105, 2000, 1999, 1.0, 1.0003, 1.0003) == 0.0


def test_index_profile_log_linear_and_bounds():
    prof = ft.IndexProfile([0.0, 1000.0, 2000.0], [3e-4, 1.5e-4, 7.5e-5])
    assert prof.n(1000.0) == pytest.approx(1.0 + 1.5e-4)
    assert prof.n(500.0) == pytest.approx(1.0 + math.sqrt(3e-4 * 1.5e-4), rel=1e-9)
    with pytest.raises(ValueError):
        prof.n(2500.0)


def test_read_index_profile_uses_column_four(tmp_path):
    path = tmp_path / "atm.dat"
    path.write_text(
        "# header\n"
        "0.000 0.11668E-02 0.10383E+04 0.27072E-03\n"
        "1.000 0.10651E-02 0.92678E+03 0.24678E-03\n"
    )
    prof = ft.read_index_profile(path)
    assert prof.height_m.tolist() == [0.0, 1000.0]
    assert prof.n(0.0) == pytest.approx(1.00027072)


def test_threshold_table_rows():
    prof = ft.IndexProfile([0.0, 30000.0], [3e-4, 1e-5])
    rows = ft.threshold_table(prof, [2000.0, 10000.0], ft.MASS_GEV)
    assert len(rows) == 2
    assert rows[0]["E_threshold_p_gev"] > rows[0]["E_threshold_mu_gev"]
    assert rows[0]["E_threshold_mu_gev"] > rows[0]["E_threshold_e_gev"]
    assert rows[1]["E_threshold_mu_gev"] > rows[0]["E_threshold_mu_gev"]
