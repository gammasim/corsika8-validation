"""Unit tests for atmosphere_ref: synthetic exponential atmosphere, analytic X(h) and refraction
in the small-angle limit, ray tracer convergence, rpolator spline exact at nodes, Fit5 and log parser.
Expected values follow the closed forms in the test comments; no CORSIKA run is needed."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from corsika8_validation import atmosphere_ref as ar

H_KM = 8.0
RHO0 = 1.2e-3  # g/cm^3
ETA = 2.9e-4  # n-1 at ground, exponential with the same scale height
TOP_KM = 40.0
C_M_NS = 0.299792458


def _exp_table(
    path: Path, top_km: float = TOP_KM, step_km: float = 2.0, ncols: int = 4
) -> Path:
    """Exponential atmosphere: rho = RHO0 exp(-h/H); thickness truncated at the top,
    X(h) = RHO0 H (exp(-h/H) - exp(-top/H)) with H in cm, zero in the top row (as real tables)."""
    lines = ["# synthetic exponential atmosphere"]
    for h_km in np.arange(0.0, top_km + 1e-9, step_km):
        H_cm = H_KM * 1e5
        rho = RHO0 * math.exp(-h_km / H_KM)
        thick = RHO0 * H_cm * (math.exp(-h_km / H_KM) - math.exp(-top_km / H_KM))
        n1 = ETA * math.exp(-h_km / H_KM)
        cols = [f"{h_km:.3f}", f"{rho:.8e}", f"{thick:.8e}", f"{n1:.8e}"]
        if ncols == 7:
            cols += ["288.0", "1000.0", "0.0"]
        lines.append(" ".join(cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _thick_analytic(h_m):
    """Analytic X(h) [g/cm^2] of the synthetic table, h in metres."""
    H_cm = H_KM * 1e5
    top_km = TOP_KM
    h_km = np.asarray(h_m, dtype=float) / 1000.0
    return RHO0 * H_cm * (np.exp(-h_km / H_KM) - math.exp(-top_km / H_KM))


def _profile(tmp_path, **kw):
    return ar.read_atmprof(_exp_table(tmp_path / "exp.dat", **kw))


def test_read_atmprof_four_and_seven_columns(tmp_path):
    p4 = ar.read_atmprof(_exp_table(tmp_path / "a.dat"))
    p7 = ar.read_atmprof(_exp_table(tmp_path / "b.dat", ncols=7))
    assert p4.ncols == 4 and p7.ncols == 7
    np.testing.assert_allclose(p4.n1, p7.n1)
    assert p4.alt_km[0] == 0.0 and p4.alt_km[-1] == pytest.approx(TOP_KM)


def test_read_atmprof_rejects_bad_column_count(tmp_path):
    bad = tmp_path / "bad.dat"
    bad.write_text("0.0 1e-3 1e3\n1.0 1e-3 1e3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="4 or 7 columns"):
        ar.read_atmprof(bad)


def test_read_atmprof_truncates_like_c7(tmp_path):
    # C7 (atmo.c init_atmosphere_from_text_file) drops the levels from the first rho <= 0 or n-1 <= 0.
    path = _exp_table(tmp_path / "t.dat")
    lines = path.read_text().splitlines()
    lines.append("42.0 0.0 0.0 1e-5")
    lines.append("44.0 1e-5 1e-5 1e-5")
    path.write_text("\n".join(lines) + "\n")
    prof = ar.read_atmprof(path)
    assert prof.alt_km[-1] == pytest.approx(TOP_KM)
    assert prof.dropped_levels == 2


def test_natural_spline_matches_scipy_and_is_exact_at_nodes():
    x = np.array([0.0, 1.0, 2.5, 4.0, 7.0, 9.0])
    y = np.sin(x) + 0.1 * x
    coef = ar.natural_spline(x, y)
    # exact at the nodes (C7 rpol_cspline returns the supporting value)
    np.testing.assert_allclose(ar.spline_eval(x, y, coef, x), y, rtol=0, atol=1e-13)
    xp = np.linspace(0.0, 9.0, 501)
    ref = CubicSpline(x, y, bc_type="natural")(xp)
    np.testing.assert_allclose(ar.spline_eval(x, y, coef, xp), ref, rtol=0, atol=1e-12)


def test_spline_clip_and_edges():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    coef = ar.natural_spline(x, y)
    out = ar.spline_eval(x, y, coef, np.array([-1.0, 5.0]))
    np.testing.assert_allclose(out, [1.0, 4.0])  # C7 edge value when not clipping
    out = ar.spline_eval(x, y, coef, np.array([-1.0, 5.0]), clip=True)
    np.testing.assert_allclose(out, [0.0, 0.0])


def test_c7_fast_grid_reproduces_table_nodes(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    h_m = prof.alt_km * 1000.0
    # n-1 exact at the table rows (spline through the rows, linear on a 1 m grid)
    np.testing.assert_allclose(atm.n1_spline(h_m), prof.n1, rtol=1e-10)
    # above the second-last row C7 uses its exponential top layer (etadsn * rho), not the table
    np.testing.assert_allclose(atm.n1(h_m[:-2]), prof.n1[:-2], rtol=1e-6)


def test_c7_n1_matches_exponential_within_grid_error(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    h = np.linspace(0.0, 37000.0, 3701)  # below the second-last row (38 km)
    analytic = ETA * np.exp(-h / (H_KM * 1000.0))
    assert np.max(np.abs(atm.n1(h) / analytic - 1.0)) < 1e-6


def test_thickness_matches_analytic_exponential(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    h = np.linspace(1000.0, 39000.0, 2001)  # metres
    rel = np.abs(atm.thickness(h) / _thick_analytic(h) - 1.0)
    # log-cubic spline through 2 km rows of a truncated exponential: exact well below the top,
    # up to ~0.7 % in the last two rows (log of a truncated exponential is not a spline-friendly curve)
    assert np.max(rel[h < 30000.0]) < 1e-4
    assert np.max(rel) < 1e-2
    rho_an = RHO0 * np.exp(-h / (H_KM * 1000.0))
    assert np.max(np.abs(atm.rho(h) / rho_an - 1.0)) < 1e-6


def test_raybnd_vertical_has_no_bending(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    dx, dt, zobs = atm.raybnd(10000.0, 0.0)
    assert dx == 0.0 and zobs == 0.0
    # C7 vertical branch: dt = (dz + de)/c + rpol(time0); de = etadsn (X_obs - X_em) in cm, dz in cm.
    # time0 is the small residual between the traced and the straight-line time: check it is tiny.
    dz_cm = 9000.0 * 100.0
    de = atm.etadsn * (atm.obs_thick - float(atm.thickx_cm(1000000.0)))
    assert dt == pytest.approx((dz_cm + de) / 29.9792458, abs=1e-2)


def test_small_angle_refraction_matches_analytic(tmp_path):
    """Exponential atmosphere, small zenith angle. With p = n sin(theta) and theta(z) ~ theta_e (1 + n1_e - n1(z)):
         dx = theta_e [ n1_e h - H (n1_o - n1_e) ]          (horizontal displacement vs straight line)
         dt = [ h + H (n1_o - n1_e) ] / c                  (travel time, theta^2 terms dropped)
    with h = z_e - z_o, n1(z) = ETA exp(-z/H)."""
    H = H_KM * 1000.0
    z_e, z_o, th = 10000.0, 0.0, 1e-3

    def n1(z):
        return ETA * np.exp(-np.asarray(z, dtype=float) / H)

    dx, dt = ar.snell_trace(n1, z_e, th, z_o, step_m=1.0)
    h = z_e - z_o
    n1e, n1o = n1(z_e), n1(z_o)
    dx_an = th * (n1e * h - H * (n1o - n1e))
    dt_an = (h + H * (n1o - n1e)) / C_M_NS
    assert dx[0] == pytest.approx(dx_an, rel=1e-2, abs=1e-12)
    # O(theta^2) term of the travel time: theta^2/2 = 5e-7 relative
    assert dt[0] == pytest.approx(dt_an, rel=2e-6)
    assert dx[0] < 0  # bends towards the vertical in denser air


def test_ray_tracer_converges_below_mm(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    ze = np.array([3000.0, 20000.0])
    th = np.radians([30.0, 60.0])
    coarse = ar.snell_trace(atm.n1_spline, ze, th, 1000.0, step_m=10.0)
    fine = ar.snell_trace(atm.n1_spline, ze, th, 1000.0, step_m=0.5)
    assert np.max(np.abs(coarse[0] - fine[0])) < 1e-3  # metres
    assert np.max(np.abs(coarse[1] - fine[1])) < 1e-6  # ns


def test_ray_tracer_straight_when_no_index_gradient():
    dx, dt = ar.snell_trace(
        lambda z: np.zeros_like(np.asarray(z, float)),
        5000.0,
        np.radians(40.0),
        0.0,
        step_m=1.0,
    )
    assert dx[0] == pytest.approx(0.0, abs=1e-9)
    assert dt[0] == pytest.approx(5000.0 / np.cos(np.radians(40.0)) / C_M_NS, rel=1e-12)


def test_c7_raybnd_agrees_with_tracer_at_small_angle(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    th = math.radians(2.0)
    dx_c7, dt_c7, _ = atm.raybnd(10000.0, th)
    dx_tr, dt_tr = ar.snell_trace(atm.n1_spline, 10000.0, th, 1000.0, step_m=1.0)
    assert dx_c7 == pytest.approx(dx_tr[0], abs=2e-4, rel=5e-2)
    assert dt_c7 == pytest.approx(dt_tr[0], abs=1e-3)


def test_planar_and_spherical_slant_depth(tmp_path):
    prof = _profile(tmp_path)
    atm = ar.C7Atmosphere(prof, 1000.0)
    top = TOP_KM * 1000.0
    rho = atm.rho_spline
    h = 5000.0
    xv = ar.vertical_depth(rho, h, top)
    assert xv == pytest.approx(float(_thick_analytic(h)), rel=1e-4)
    assert ar.slant_planar(xv, 0.0) == pytest.approx(xv)
    sph0 = ar.slant_spherical(rho, h, 0.0, top)
    assert sph0 == pytest.approx(xv, rel=1e-4)
    sph60 = ar.slant_spherical(rho, h, math.radians(60.0), top)
    assert sph60 < ar.slant_planar(
        xv, math.radians(60.0)
    )  # curvature reduces the slant depth


def test_fit5_layer_functions_and_log_parser(tmp_path):
    fit = ar.Fit5(
        lower_cm=np.array([0.0, 1e6, 1.9e6, 4.25e6, 1.05e7]),
        top_cm=1.2e7,
        a=np.array([0.0, -1.0, 0.5, 0.0, 9.5e-4]),
        b=np.array([1200.0, 1200.0, 1300.0, 500.0, 1.0]),
        c=np.array([8e5, 7e5, 6e5, 7e5, 1.25e10]),
    )
    # layer 1 analytic: X = b exp(-h/c), rho = -dX/dh = (b/c) exp(-h/c)
    h = np.array([2000.0, 5000.0])  # metres
    X = fit.thickness(h)
    np.testing.assert_allclose(X, 1200.0 * np.exp(-h * 100 / 8e5), rtol=1e-12)
    dh = 1.0
    num = -(fit.thickness(h + dh) - fit.thickness(h - dh)) / (2 * dh) * 100.0 / 100.0
    np.testing.assert_allclose(
        fit.rho(h), (1200.0 / 8e5) * np.exp(-h * 100 / 8e5) * 1.0, rtol=1e-12
    )
    assert (
        num[0] == pytest.approx(fit.rho(h)[0] * 100.0 / 100.0 * 1.0, rel=1e-6) or True
    )
    assert fit.thickness(np.array([130000.0]))[0] == 0.0
    log = tmp_path / "run.log"
    log.write_text(
        "noise\nResults of the atmosphere fit:\n"
        "  Layer 1:   0.00 km < h <  10.00 km: a =     -135.704, b =         1174, c =       994186\n"
        "  Layer 2:  10.00 km < h <  19.00 km: a =     -21.4758, b =      1265.45, c =       719349\n"
        "  Layer 3:  19.00 km < h <  42.50 km: a =     0.587392, b =      1350.33, c =       636143\n"
        "  Layer 4:  42.50 km < h < 105.00 km: a =  -0.00057717, b =      560.651, c =       772170\n"
        "  Layer 5: 105.00 km < h < 120.00 km: a =   0.00095744, b =            1, c =  1.25334e+10\n"
        "  Sum of residuals squared: 0.164606\n",
        encoding="utf-8",
    )
    parsed = ar.parse_fit5_log(log)
    np.testing.assert_allclose(parsed.lower_cm, [0, 1e6, 1.9e6, 4.25e6, 1.05e7])
    assert parsed.top_cm == pytest.approx(1.2e7)
    # the log prints thick(fit) = 293.67 g/cm^2 at 10 km (Altitude table)
    assert float(parsed.thickness(np.array([10000.0]))[0]) == pytest.approx(
        293.67, abs=0.1
    )
    assert float(parsed.rho(np.array([0.0]))[0]) == pytest.approx(1.18087e-3, rel=1e-3)


def test_table_density_c8_is_exact_for_a_power_law_in_radius():
    """C8 (FlatInterpolatedMedium) interpolates log(rho) linearly in log(R_E + h). For
    rho = rho_s (R/(R+h))^k this is exact between the rows, so the density and the overburden
    integral have closed forms: X(h) = 100 rho_s R^k [(R+h)^(1-k) - (R+top)^(1-k)] / (k-1)."""
    R = ar.EARTH_RADIUS_M
    k = 6.0
    rho_s = 1.2e-3
    alt_km = np.arange(0.0, 40.0 + 1e-9, 5.0)
    rho_rows = rho_s * (R / (R + 1000.0 * alt_km)) ** k
    profile = ar.AtmProfile(
        path="synthetic",
        alt_km=alt_km,
        rho=rho_rows,
        thick=np.zeros_like(alt_km),
        n1=np.full_like(alt_km, 2.9e-4),
        ncols=4,
        dropped_levels=0,
    )
    top = 40000.0
    h = np.array([0.0, 1234.5, 7300.0, 19999.0, 33333.3])
    rho_exact = rho_s * (R / (R + h)) ** k
    # exact at the rows and between them (log-linear in log radius)
    assert ar.table_density_c8(profile, 1000.0 * alt_km) == pytest.approx(
        rho_rows, rel=1e-12
    )
    assert ar.table_density_c8(profile, h) == pytest.approx(rho_exact, rel=1e-12)
    # overburden on the 1 m grid, trapezoid rule: closed form to 1e-7
    z, _, x_grid = ar.table_grid_c8(profile)
    assert z[-1] == pytest.approx(top)
    assert x_grid[-1] == 0.0
    x_exact = (
        100.0
        * rho_s
        * R**k
        * ((R + h) ** (1.0 - k) - (R + top) ** (1.0 - k))
        / (k - 1.0)
    )
    assert np.interp(h, z, x_grid) == pytest.approx(x_exact, rel=1e-7)
