"""Reader tests on synthetic data (no CORSIKA run, no eventio file)."""

import math
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from corsika8_validation import readers
from corsika8_validation.readers import (
    C8Run,
    Telescope,
    c7_array_offset_m,
    c7_bunches,
    iter_c7_showers,
    shower_direction,
)


def test_shower_direction_vertical_and_20deg():
    a = shower_direction(0.0, 0.0)
    assert np.allclose(a, [0, 0, -1])
    a = shower_direction(20.0, 0.0)
    assert np.allclose(
        a, [math.sin(math.radians(20)), 0.0, -math.cos(math.radians(20))]
    )
    assert math.isclose(np.linalg.norm(shower_direction(37.0, 123.0)), 1.0)


def test_c8_frame_mapping_is_identity_and_explicit():
    assert readers.c8_to_validation_xy(1.5, -2.0) == (1.5, -2.0)


def test_c7_array_offset_sign():
    # eventio reports impact = -array offset (cm)
    assert math.isclose(c7_array_offset_m(-250.0), 2.5)
    assert math.isclose(c7_array_offset_m(0.0), 0.0)


def test_c7_bunches_positions_units_and_plane():
    tel = Telescope(index=1, x_m=50.0, y_m=-10.0, z_m=12.5, r_m=12.5)
    raw = np.zeros(
        2,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("cx", "f4"),
            ("cy", "f4"),
            ("time", "f4"),
            ("zem", "f4"),
            ("photons", "f4"),
        ],
    )
    raw["x"] = [100.0, 0.0]  # cm, relative to the shifted telescope centre
    raw["y"] = [0.0, 200.0]
    raw["zem"] = [1_000_000.0, 1_100_000.0]  # cm
    raw["time"] = [5.0, 7.0]
    raw["photons"] = [3.0, 4.0]
    b = c7_bunches(raw, tel, offset_x_m=2.0, offset_y_m=1.0)
    assert np.allclose(b.x_m, [50 + 2 + 1.0, 50 + 2 + 0.0])
    assert np.allclose(b.y_m, [-10 + 1 + 0.0, -10 + 1 + 2.0])
    assert np.allclose(b.zem_m, [10_000.0, 11_000.0])
    assert np.allclose(b.t_ns, [5.0, 7.0])
    assert np.allclose(b.photons, [3.0, 4.0])
    assert b.plane_z_m == 12.5
    assert len(c7_bunches(None, tel, 0, 0)) == 0


def _ev(number, reuse, bunches=None):
    return SimpleNamespace(
        event_number=number,
        reuse=reuse,
        impact_x=-100.0 * reuse,
        impact_y=0.0,
        reuse_weight=2.0e4,
        photon_bunches=bunches or {},
        header={
            "zenith": 0.0,
            "azimuth": 0.0,
            "total_energy": 100.0,
            "first_interaction_height": 2.5e6,
            "run_number": 1,
        },
    )


def test_c7_grouping_by_event_number_with_reuses():
    tels = (Telescope(0, 0.0, 0.0, 12.5, 12.5), Telescope(1, 50.0, 0.0, 12.5, 12.5))
    events = [_ev(1, 1), _ev(1, 2), _ev(7, 1, {0: np.zeros(0)})]
    showers = list(iter_c7_showers(events, tels))
    assert [s.shower_index for s in showers] == [0, 1]
    assert [r.reuse_id for r in showers[0].reuses] == [0, 1]
    assert math.isclose(
        showers[0].reuses[1].offset_x_m, 2.0
    )  # reuse 2: impact -200 cm -> +2 m
    assert math.isclose(showers[0].reuses[0].area_weight, 2.0)  # 2e4 cm^2
    assert math.isclose(showers[0].header["energy_gev"], 100.0)
    assert math.isclose(showers[0].header["zenith_deg"], 0.0)


def _write_c8_run(d, n_use=2, n_tel=2):
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "n_tel": n_tel,
        "n_use": n_use,
        "time_offset": 1.0,
        "observers": {
            "obs": {
                "id": 0,
                "position": [0.0, 0.0, 6371000.0 + 2156 + 12.5],
                "radius": 12.5,
            },
            "obs1": {
                "id": 1,
                "position": [50.0, 0.0, 6371000.0 + 2156 + 12.5],
                "radius": 12.5,
            },
        },
    }
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    # shower 0: obsId 0 (use 0, tel 0) two hits; obsId 3 (use 1, tel 1) one hit.
    # shower 1: obsId 1 (use 0, tel 1) one hit; the rest empty.
    light = pa.table(
        {
            "shower": pa.array([0, 0, 0, 1], type=pa.int32()),
            "obsId": pa.array([0, 0, 3, 1], type=pa.int32()),
            "hitX": pa.array([1.0, 2.0, 0.5, -1.0], type=pa.float32()),
            "hitY": pa.array([0.0, 0.0, 0.0, 3.0], type=pa.float32()),
            "dirX": pa.array([0.1, 0.1, 0.1, 0.2], type=pa.float32()),
            "dirY": pa.array([0.0, 0.0, 0.0, 0.0], type=pa.float32()),
            "emissionAlt": pa.array(
                [10000.0, 11000.0, 9000.0, 8000.0], type=pa.float32()
            ),
            "wavelength": pa.array([400.0] * 4, type=pa.float32()),
            "time": pa.array([-30.0, -29.0, -20.0, 5.0], type=pa.float32()),
            "weight": pa.array([1.0, 1.0, 2.0, 3.0], type=pa.float32()),
        }
    )
    pq.write_table(light, d / "light.parquet")
    off = pa.table(
        {
            "shower": pa.array([0, 0, 1, 1], type=pa.int32()),
            "useId": pa.array([0, 1, 0, 1], type=pa.int32()),
            "xOffset": pa.array([0.0, 10.0, 0.0, -4.0], type=pa.float64()),
            "yOffset": pa.array([0.0, -5.0, 0.0, 2.0], type=pa.float64()),
            "areaWeight": pa.array([100.0, 100.0, 100.0, 100.0], type=pa.float64()),
        }
    )
    pq.write_table(off, d / "array_offsets.parquet")


def test_c8_run_grouping_positions_and_batches(tmp_path):
    d = tmp_path / "cherenkov"
    _write_c8_run(d)
    run = C8Run(d, z_m=12.5)
    assert [t.x_m for t in run.telescopes] == [0.0, 50.0]
    # batch size 2 forces batch boundaries inside shower 0
    showers = list(run.iter_showers(batch_size=2))
    assert [s.shower_index for s in showers] == [0, 1]
    s0 = showers[0]
    assert [r.reuse_id for r in s0.reuses] == [0, 1]
    assert math.isclose(s0.reuses[1].offset_x_m, 10.0)
    assert math.isclose(s0.reuses[1].offset_y_m, -5.0)
    assert math.isclose(s0.reuses[0].area_weight, 100.0)
    # use 0, telescope 0: two rows at base + hit
    b = s0.reuses[0].bunches[0]
    assert np.allclose(b.x_m, [1.0, 2.0])
    assert np.allclose(b.y_m, [0.0, 0.0])
    assert np.allclose(b.t_ns, [-30.0, -29.0])
    assert np.allclose(b.photons, [1.0, 1.0])
    assert b.plane_z_m == 12.5
    # use 1, telescope 1 (obsId 3): base (50, 0) + offset (10, -5) + hit (0.5, 0)
    b3 = s0.reuses[1].bunches[1]
    assert np.allclose(b3.x_m, [60.5])
    assert np.allclose(b3.y_m, [-5.0])
    # empty telescope is absent from the dict
    assert 1 not in s0.reuses[0].bunches
    # shower 1: obsId 1 = use 0, telescope 1; base (50,0) + offset (0,0) + hit (-1, 3)
    b1 = showers[1].reuses[0].bunches[1]
    assert np.allclose(b1.x_m, [49.0])
    assert np.allclose(b1.y_m, [3.0])


def test_c8_non_contiguous_shower_rows_rejected(tmp_path):
    import pytest

    d = tmp_path / "cherenkov"
    _write_c8_run(d)
    run = C8Run(d, z_m=12.5)
    bad = [
        {
            "shower": np.array([0]),
            "obsId": np.array([0]),
            "hitX": np.array([0.0]),
            "hitY": np.array([0.0]),
            "dirX": np.array([0.0]),
            "dirY": np.array([0.0]),
            "emissionAlt": np.array([1.0]),
            "time": np.array([0.0]),
            "weight": np.array([1.0]),
        },
        {
            "shower": np.array([1]),
            "obsId": np.array([0]),
            "hitX": np.array([0.0]),
            "hitY": np.array([0.0]),
            "dirX": np.array([0.0]),
            "dirY": np.array([0.0]),
            "emissionAlt": np.array([1.0]),
            "time": np.array([0.0]),
            "weight": np.array([1.0]),
        },
        {
            "shower": np.array([0]),
            "obsId": np.array([0]),
            "hitX": np.array([0.0]),
            "hitY": np.array([0.0]),
            "dirX": np.array([0.0]),
            "dirY": np.array([0.0]),
            "emissionAlt": np.array([1.0]),
            "time": np.array([0.0]),
            "weight": np.array([1.0]),
        },
    ]
    with pytest.raises(ValueError, match="not contiguous"):
        list(readers.iter_c8_showers(bad, {}, run.telescopes, 2, 2))


def test_iter_c8_showers_fills_showers_without_light():
    import numpy as np

    from corsika8_validation.readers import Telescope, iter_c8_showers

    tel = (Telescope(0, 0.0, 0.0, 12.5, 12.5),)
    batch = {
        k: np.zeros(2, dtype=np.float32)
        for k in ("hitX", "hitY", "dirX", "dirY", "emissionAlt", "time", "weight")
    }
    batch["shower"] = np.array([1, 1])
    batch["obsId"] = np.array([0, 0])
    showers = list(iter_c8_showers([batch], {}, tel, 1, 1, n_showers=4))
    assert [s.shower_index for s in showers] == [0, 1, 2, 3]
    assert [len(s.reuses[0].bunches) for s in showers] == [0, 1, 0, 0]
