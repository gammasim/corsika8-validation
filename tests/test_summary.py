"""Summary and profile tests on synthetic data."""

import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from corsika8_validation import profiles, summary
from corsika8_validation.readers import (
    Bunches,
    ReuseLight,
    ShowerLight,
    Telescope,
    shower_direction,
)

C = 0.299792458  # m/ns


def test_fixchi_shift_matches_level2_value():
    shift = summary.c7_time_shift_ns(15001.15, 20.0)
    assert abs(shift - 372715.99) < 0.02


def test_plane_time_correction_vertical_shower():
    # shower at zenith 0, telescope centre at z = 12.5 m: p.a = -12.5 m, so t_rel = t + 12.5 / c
    a = shower_direction(0.0, 0.0)
    b = Bunches(
        x_m=np.array([0.0]),
        y_m=np.array([0.0]),
        cx=np.zeros(1),
        cy=np.zeros(1),
        t_ns=np.array([10.0]),
        zem_m=np.array([10000.0]),
        photons=np.array([1.0]),
        plane_z_m=12.5,
    )
    t = summary.bunch_times_rel_ns(b, a, time_shift_ns=0.0)
    assert math.isclose(t[0], 10.0 + 12.5 / C, rel_tol=1e-12)


def test_plane_time_correction_inclined_shower_with_offset():
    th = math.radians(20.0)
    a = shower_direction(20.0, 0.0)
    b = Bunches(
        x_m=np.array([100.0]),
        y_m=np.array([-30.0]),
        cx=np.zeros(1),
        cy=np.zeros(1),
        t_ns=np.array([-5.0]),
        zem_m=np.array([10000.0]),
        photons=np.array([1.0]),
        plane_z_m=12.5,
    )
    p_dot_a = 100.0 * math.sin(th) + 0.0 - 12.5 * math.cos(th)
    expected = -5.0 + 372715.99 - p_dot_a / C
    t = summary.bunch_times_rel_ns(b, a, time_shift_ns=372715.99)
    assert math.isclose(t[0], expected, rel_tol=1e-12)


def _bunches(x, y, t, ph, z=0.0, zem=None):
    x = np.asarray(x, float)
    return Bunches(
        x_m=x,
        y_m=np.asarray(y, float),
        cx=np.zeros(x.size),
        cy=np.zeros(x.size),
        t_ns=np.asarray(t, float),
        zem_m=np.full(x.size, 10000.0) if zem is None else np.asarray(zem, float),
        photons=np.asarray(ph, float),
        plane_z_m=z,
    )


def test_density_mean_time_and_rms_for_known_bunches():
    tel = Telescope(0, 0.0, 0.0, 0.0, 12.5)
    a = shower_direction(0.0, 0.0)
    # z = 0 and x = y = 0: no plane correction
    b = _bunches([0.0, 0.0], [0.0, 0.0], [10.0, 20.0], [100.0, 300.0], z=0.0)
    v = summary.telescope_row_values(b, tel, a, 0.0)
    assert v["photons"] == 400.0
    assert math.isclose(v["density_m2"], 400.0 / (math.pi * 12.5**2))
    assert math.isclose(v["t_mean_ns"], (100 * 10 + 300 * 20) / 400)
    assert math.isclose(v["t_rms_ns"], math.sqrt((100 * 7.5**2 + 300 * 2.5**2) / 400))
    assert math.isclose(v["emission_alt_m"], 10000.0)


def test_empty_telescope_row_has_zero_photons_and_nan_times():
    tel = Telescope(2, 100.0, 0.0, 12.5, 12.5)
    v = summary.telescope_row_values(None, tel, shower_direction(0.0, 0.0), 0.0)
    assert v["photons"] == 0.0
    assert v["density_m2"] == 0.0
    assert (
        math.isnan(v["t_mean_ns"])
        and math.isnan(v["t_rms_ns"])
        and math.isnan(v["emission_alt_m"])
    )
    v2 = summary.telescope_row_values(
        Bunches.empty(12.5), tel, shower_direction(0.0, 0.0), 0.0
    )
    assert v2["photons"] == 0.0 and math.isnan(v2["t_mean_ns"])


def test_shower_rows_include_empty_telescopes_and_reuses():
    tels = (Telescope(0, 0.0, 0.0, 12.5, 12.5), Telescope(1, 50.0, 0.0, 12.5, 12.5))
    sh = ShowerLight(
        code="c8",
        shower_index=0,
        reuses=[
            ReuseLight(0, 0.0, 0.0, 0.0, {0: _bunches([0.0], [0.0], [1.0], [5.0])}),
            ReuseLight(1, 3.0, -2.0, 0.0, {}),
        ],
    )
    rows, total = summary.shower_rows(
        sh,
        case_id="c",
        block=0,
        shower_id=7,
        telescopes=tels,
        direction=shower_direction(0.0, 0.0),
    )
    assert len(rows) == 4
    assert total == 5.0
    assert {r["shower_id"] for r in rows} == {7}
    r = next(x for x in rows if x["reuse_id"] == 1 and x["tel_id"] == 1)
    assert r["photons"] == 0.0 and math.isnan(r["t_mean_ns"])
    assert r["offset_x_m"] == 3.0 and r["offset_y_m"] == -2.0


def _case(tmp_path=None, **over):
    case = {
        "id": "shower.test",
        "zenith_deg": 20.0,
        "azimuth_deg": 0.0,
        "block_size": 5,
        "start": {"mode": "fixed_height", "height_m": 25000},
        "telescopes": {
            "x_m": [0.0, 50.0],
            "y_m": [0.0, 0.0],
            "z_m": 12.5,
            "radius_m": 12.5,
        },
        "analysis": {"radial_edges_m": [0, 75, 125], "azimuth_bins": 1},
    }
    case.update(over)
    return case


def _write_c8_block(d):
    cher = d / "out" / "cherenkov"
    cher.mkdir(parents=True)
    cfg = {
        "n_tel": 2,
        "n_use": 1,
        "time_offset": 0.0,
        "observers": {
            "obs": {"id": 0, "position": [0.0, 0.0, 6.4e6], "radius": 12.5},
            "obs1": {"id": 1, "position": [50.0, 0.0, 6.4e6], "radius": 12.5},
        },
    }
    (cher / "config.yaml").write_text(yaml.safe_dump(cfg))
    light = pa.table(
        {
            "shower": pa.array([1, 1], type=pa.int32()),
            "obsId": pa.array([0, 0], type=pa.int32()),
            "hitX": pa.array([0.0, 0.0], type=pa.float32()),
            "hitY": pa.array([0.0, 0.0], type=pa.float32()),
            "dirX": pa.array([0.0, 0.0], type=pa.float32()),
            "dirY": pa.array([0.0, 0.0], type=pa.float32()),
            "emissionAlt": pa.array([10000.0, 10000.0], type=pa.float32()),
            "wavelength": pa.array([400.0, 400.0], type=pa.float32()),
            "time": pa.array([0.0, 2.0], type=pa.float32()),
            "weight": pa.array([3.0, 1.0], type=pa.float32()),
        }
    )
    pq.write_table(light, cher / "light.parquet")
    pq.write_table(
        pa.table(
            {
                "shower": pa.array([1], type=pa.int32()),
                "useId": pa.array([0], type=pa.int32()),
                "xOffset": pa.array([0.0]),
                "yOffset": pa.array([0.0]),
                "areaWeight": pa.array([0.0]),
            }
        ),
        cher / "array_offsets.parquet",
    )


def test_summarize_c8_end_to_end(tmp_path):
    run = tmp_path / "block-001"
    _write_c8_block(run)
    s_path, sh_path = summary.summarize_c8(
        run, _case(), block=1, out_dir=tmp_path / "out"
    )
    t = pq.read_table(s_path)
    assert t.column_names == summary.SUMMARY_COLUMNS
    # 1 shower x 1 reuse x 2 telescopes
    assert t.num_rows == 2
    d = t.to_pydict()
    assert d["shower_id"] == [6, 6]  # block 1 * block_size 5 + shower index 1
    assert d["photons"][0] == 4.0 and d["photons"][1] == 0.0
    assert math.isnan(d["t_mean_ns"][1])
    # z = 12.5 at zenith 20: correction 12.5 cos20 / c added to the times
    assert math.isclose(
        d["t_mean_ns"][0], 0.5 + 12.5 * math.cos(math.radians(20)) / C, rel_tol=1e-9
    )
    st = pq.read_table(sh_path).to_pydict()
    assert st["photons_total"] == [4.0]
    assert math.isnan(st["xmax_gcm2"][0])  # no profile file


def test_fixed_depth_needs_height(tmp_path):
    case = _case(start={"mode": "fixed_depth", "depth_gcm2": 135.8})
    run = tmp_path / "block-001"
    run.mkdir()
    with pytest.raises(ValueError, match="h_start_m"):
        summary.summarize_c7(run, case, block=0)


def test_summary_main_argv_parsing_error_without_args():
    with pytest.raises(SystemExit):
        summary.main([])


def test_c7_long_profile_peak_and_c8_profile(tmp_path):
    rows = [
        "LONGITUDINAL DISTRIBUTION IN X",
        "header",
        "100.0 0 0 0 0 0 0 1.0",
        "200.0 0 0 0 0 0 0 5.0",
        "300.0 0 0 0 0 0 0 2.0",
    ]
    long_path = tmp_path / "DAT000001.long"
    long_path.write_text("\n".join(rows) + "\n")
    res = profiles.c7_xmax_nmax(long_path, zenith_deg=0.0, t_first_gcm2=0.0)
    assert len(res) == 1
    xmax, nmax = res[0]
    assert math.isclose(xmax, 200.0 + 0.5 * (1 - 2) / (1 - 10 + 2) * 100.0)
    assert nmax == 5.0

    prof = tmp_path / "profile.parquet"
    pq.write_table(
        pa.table(
            {
                "shower": pa.array([0, 0, 0], type=pa.int32()),
                "X": pa.array([10.0, 20.0, 30.0]),
                "charged": pa.array([1.0, 4.0, 2.0]),
                "hadron": pa.array([0.0, 0.0, 0.0]),
            }
        ),
        prof,
    )
    got = profiles.c8_xmax_nmax(prof)
    assert math.isclose(got[0][0], 20.0 + 0.5 * (1 - 2) / (1 - 8 + 2) * 10.0)
    assert got[0][1] == 4.0


def test_c8_profile_unknown_columns_raise():
    with pytest.raises(ValueError):
        profiles.c8_profile_columns(["shower", "foo", "bar"])


def test_atmosphere_thickness_log_interpolation(tmp_path):
    p = tmp_path / "atmprof.dat"
    p.write_text("# header\n0.0 1.0 1000.0 0.1\n10.0 0.1 100.0 0.01\n")
    # midpoint in log space: sqrt(1000 * 100) = 316.23
    assert math.isclose(
        profiles.atmosphere_thickness_gcm2(p, 5000.0),
        math.sqrt(1000 * 100),
        rel_tol=1e-9,
    )
    with pytest.raises(ValueError):
        profiles.atmosphere_thickness_gcm2(p, 20000.0)
