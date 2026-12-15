import json
import math
from pathlib import Path

import pytest

from corsika8_validation.segments import (
    SEGMENT_COLUMNS,
    Bunch,
    Segment,
    TableError,
    check_segments,
    main,
    read_emission_table,
    read_segment_table,
    write_emission_table,
    write_segment_table,
)
from corsika8_validation.synthetic import make_synthetic

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "segments"


def _segment(**overrides) -> Segment:
    """Vertical electron step, 0.5 m long, constant index."""
    values = {
        "event_id": 1,
        "track_id": 1,
        "segment": 0,
        "pdg": 11,
        "charge": -1,
        "mass_gev": 0.000511,
        "x0": 0.0,
        "y0": 0.0,
        "z0": 3000.0,
        "x1": 0.0,
        "y1": 0.0,
        "z1": 2999.5,
        "ux": 0.0,
        "uy": 0.0,
        "uz": -1.0,
        "e0": 1.0,
        "e1": 0.99,
        "t0": 0.0,
        "t1": 1.0,
        "path_length": 0.5,
        "weight": 1.0,
        "n0": 1.0003,
        "n1": 1.0003,
        "flags": 4,
    }
    values.update(overrides)
    return Segment(**values)


def _meta() -> dict:
    from corsika8_validation.segments import make_meta

    return make_meta(
        generator="test",
        source={"file": None, "sha256": None, "code_revision": None},
        atmosphere={"file": None, "sha256": None},
        time_zero="test clock",
    )


def _issues(*segments: Segment) -> list[str]:
    return check_segments(list(segments))


def test_synthetic_fixture_is_valid_and_round_trips(tmp_path):
    segments, meta = read_segment_table(FIXTURES / "synthetic.csv")
    assert check_segments(segments) == []
    assert len(segments) == 30
    out = tmp_path / "copy.csv"
    write_segment_table(out, segments, meta)
    again, meta_again = read_segment_table(out)
    assert again == segments
    assert meta_again == meta


def test_make_synthetic_is_valid():
    segments, _meta = make_synthetic()
    assert check_segments(segments) == []
    assert all(s.flags & 4 for s in segments)


def test_header_is_the_v1_column_order():
    assert SEGMENT_COLUMNS[:3] == ("event_id", "track_id", "segment")
    assert SEGMENT_COLUMNS[-1] == "flags"
    assert len(SEGMENT_COLUMNS) == 24


def test_valid_segment_has_no_issues():
    assert _issues(_segment()) == []


def test_path_longer_than_chord_is_accepted_and_kept_separate():
    s = _segment(z1=2999.5, path_length=0.5005)
    assert s.chord_length == pytest.approx(0.5)
    assert s.path_length == pytest.approx(0.5005)
    assert _issues(s) == []


def test_chord_longer_than_path_is_rejected():
    assert any("exceeds path_length" in i for i in _issues(_segment(path_length=0.4)))


def test_non_unit_direction_is_rejected():
    assert any("unit vector" in i for i in _issues(_segment(ux=0.1, uy=0.0, uz=-1.0)))


def test_energy_below_mass_is_rejected():
    assert any("rest mass" in i for i in _issues(_segment(e1=0.0001)))


def test_energy_increase_within_segment_is_rejected():
    assert any("energy increases" in i for i in _issues(_segment(e0=1.0, e1=1.1)))


def test_flag_two_requires_nan_indices():
    bad = _segment(flags=2)
    assert any("flag 2" in i for i in _issues(bad))
    nan = _segment(flags=2, n0=math.nan, n1=math.nan)
    assert _issues(nan) == []


def test_nan_index_without_flag_two_is_rejected():
    assert any("n0 must be finite" in i for i in _issues(_segment(n0=math.nan)))


def test_unknown_flag_bit_is_rejected():
    assert any("unknown flags" in i for i in _issues(_segment(flags=8)))


def test_nonmonotonic_row_order_is_rejected():
    a = _segment(segment=0)
    b = _segment(segment=1, z0=2999.5, z1=2999.0, t0=1.0, t1=2.0, e0=0.99, e1=0.98)
    assert any("order" in i for i in _issues(b, a))


def test_segment_numbers_must_be_consecutive():
    a = _segment(segment=0)
    b = _segment(segment=2, z0=2999.5, z1=2999.0, t0=1.0, t1=2.0, e0=0.99, e1=0.98)
    assert any("consecutive" in i or "0..1" in i for i in _issues(a, b))


def test_time_must_not_go_back_between_segments():
    a = _segment(segment=0, t0=0.0, t1=5.0)
    b = _segment(segment=1, z0=2999.5, z1=2999.0, t0=1.0, t1=6.0, e0=0.99, e1=0.98)
    assert any("earlier than the end" in i for i in _issues(a, b))


def test_particle_identity_must_not_change_within_track():
    a = _segment(segment=0)
    b = _segment(
        segment=1,
        pdg=-11,
        charge=1,
        z0=2999.5,
        z1=2999.0,
        t0=1.0,
        t1=2.0,
        e0=0.99,
        e1=0.98,
    )
    assert any("identity" in i for i in _issues(a, b))


def test_duplicate_key_is_rejected():
    assert any("duplicate" in i for i in _issues(_segment(), _segment()))


def test_write_refuses_invalid_table(tmp_path):
    with pytest.raises(TableError):
        write_segment_table(tmp_path / "bad.csv", [_segment(ux=0.5)], _meta())


def test_read_rejects_wrong_header(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n")
    (tmp_path / "x.meta.json").write_text(json.dumps(_meta()))
    with pytest.raises(TableError, match="columns"):
        read_segment_table(path)


def test_read_requires_sidecar(tmp_path):
    write_segment_table(tmp_path / "t.csv", [_segment()], _meta())
    (tmp_path / "t.meta.json").unlink()
    with pytest.raises(TableError, match="sidecar"):
        read_segment_table(tmp_path / "t.csv")


def test_meta_schema_and_units_are_checked(tmp_path):
    meta = _meta()
    meta["units"] = {"length": "cm", "time": "ns", "energy": "GeV"}
    with pytest.raises(TableError, match="units"):
        write_segment_table(tmp_path / "t.csv", [_segment()], meta)


def test_meta_fields_on_disk(tmp_path):
    write_segment_table(tmp_path / "t.csv", [_segment()], _meta())
    meta = json.loads((tmp_path / "t.meta.json").read_text())
    assert meta["schema"] == "c8val-segments"
    assert meta["version"] == 1
    assert meta["observation_level_m"] == 2156.0
    assert meta["frame"].startswith("x north, y west, z up")


def test_emission_round_trip_with_sidecar(tmp_path):
    bunches = [
        Bunch(1, 1, 0, 1, 0.5, 0.0, 0.0, 2999.9, 0.1, 0.0, 0.0, -1.0, 0.9997),
        Bunch(1, 1, 0, 3, 0.4, 0.0, 0.0, 2999.5, 0.5, 0.0, 0.0, -1.0, 0.9997),
    ]
    info = [{"event_id": 1, "track_id": 1, "segment": 0, "substeps": 3, "loopfl": 1}]
    write_emission_table(tmp_path / "e.csv", bunches, info)
    table = read_emission_table(tmp_path / "e.csv")
    assert table.bunches == bunches
    assert table.segment_info[(1, 1, 0)]["substeps"] == 3
    assert table.meta["schema"] == "c8val-emission"


def test_emission_without_sidecar_reads_with_no_meta(tmp_path):
    write_emission_table(tmp_path / "e.csv", [], [])
    (tmp_path / "e.meta.json").unlink()
    table = read_emission_table(tmp_path / "e.csv")
    assert table.meta is None and table.bunches == []


def test_emission_rejects_duplicate_substep(tmp_path):
    b = Bunch(1, 1, 0, 1, 0.5, 0.0, 0.0, 2999.9, 0.1, 0.0, 0.0, -1.0, 0.9997)
    with pytest.raises(TableError, match="duplicate"):
        write_emission_table(tmp_path / "e.csv", [b, b], [])


def test_cli_validate_and_synth(tmp_path, capsys):
    assert main(["synth", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "synthetic.csv").exists()
    assert (tmp_path / "synthetic.meta.json").exists()
    assert main(["validate", str(tmp_path / "synthetic.csv")]) == 0
    bad = tmp_path / "bad.csv"
    text = (tmp_path / "synthetic.csv").read_text().splitlines()
    fields = text[1].split(",")
    fields[12] = "0.5"  # ux no longer unit
    text[1] = ",".join(fields)
    bad.write_text("\n".join(text) + "\n")
    (tmp_path / "bad.meta.json").write_text(
        (tmp_path / "synthetic.meta.json").read_text()
    )
    assert main(["validate", str(bad)]) == 2
