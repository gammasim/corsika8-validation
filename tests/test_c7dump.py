import hashlib
from pathlib import Path

import pytest

from corsika8_validation.c7dump import (
    C7DumpError,
    convert_dump,
    convert_dump_to_dir,
    parse_c7_dump,
    parse_c7_dump_text,
    pdg_from_mass_charge,
)
from corsika8_validation.segments import (
    check_segments,
    read_emission_table,
    read_segment_table,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "segments"
DUMP = FIXTURES / "c7_handmade_dump.txt"


def _t_line(
    id_=1, *, amass=0.000511, charge=-1.0, zbeg=300000.0, zend=299950.0, wmean=1.0
):
    vals = [
        50.0,
        0.0,
        0.0,
        wmean,
        1.0,
        1.0,
        0.0,
        0.0,
        zbeg,
        0.0,
        0.0,
        zend,
        0.0,
        1e-9,
        amass,
        charge,
        1.0,
        1.0003,
        1.0003,
        100.0,
        1.0,
        3.0,
        1.0,
    ]
    return "T " + f"{id_}" + "".join(f" {v:.15E}" for v in vals)


def _b_line(id_=1, istc=1):
    vals = [0.5, 0.0, 0.0, 299991.0, 1e-10, 0.0, 0.0, 0.999, 1.0003]
    return "B " + f"{id_} {istc}" + "".join(f" {v:.15E}" for v in vals)


def test_parse_fixture_counts_and_ids():
    dump = parse_c7_dump(DUMP)
    assert [s.id for s in dump.steps] == [1, 2, 3]
    assert [len(s.bunches) for s in dump.steps] == [3, 1, 2]
    assert dump.sha256 == hashlib.sha256(DUMP.read_bytes()).hexdigest()
    first = dump.steps[0]
    assert first.stepcr == pytest.approx(50.0)
    assert (first.mstepc, first.loopfl) == (3, 1)
    assert first.cersiz == pytest.approx(1.0)
    assert first.eta1i == pytest.approx(1.0003)
    assert first.bunches[0].istc == 1


def test_fields_map_to_the_patch_order():
    text = "# comment\n" + _t_line(7, zbeg=123.0, zend=122.0, wmean=0.6) + "\n"
    step = parse_c7_dump_text(text).steps[0]
    assert step.id == 7
    assert step.zbeg == pytest.approx(123.0)
    assert step.zend == pytest.approx(122.0)
    assert step.wmean == pytest.approx(0.6)
    assert step.tend == pytest.approx(1e-9)
    assert step.charge == pytest.approx(-1.0)
    assert step.eta1i == pytest.approx(1.0003)
    assert step.cyield == pytest.approx(100.0)


def test_bad_field_count_is_reported_with_line():
    with pytest.raises(C7DumpError, match=r"<dump>:2:"):
        parse_c7_dump_text("# h\nT 1 2 3\n")


def test_b_line_without_t_line_is_rejected():
    with pytest.raises(C7DumpError, match="matching T"):
        parse_c7_dump_text(_b_line(1, 1) + "\n")


def test_unknown_tag_is_rejected():
    with pytest.raises(C7DumpError, match="unknown tag"):
        parse_c7_dump_text("X 1 2 3\n")


def test_duplicate_t_id_is_rejected():
    with pytest.raises(C7DumpError, match="duplicate"):
        parse_c7_dump_text(_t_line(1) + "\n" + _t_line(1) + "\n")


@pytest.mark.parametrize(
    "mass, charge, pdg",
    [
        (0.000511, -1, 11),
        (0.000511, 1, -11),
        (0.10566, -1, 13),
        (0.10566, 1, -13),
        (0.13957, 1, 211),
        (0.13957, -1, -211),
        (0.49368, -1, -321),
        (0.93827, 1, 2212),
        (0.93827, -1, -2212),
    ],
)
def test_pdg_mapping(mass, charge, pdg):
    code, warning = pdg_from_mass_charge(mass, float(charge))
    assert code == pdg
    assert warning is None


def test_unknown_mass_gives_pdg_zero_and_warning():
    code, warning = pdg_from_mass_charge(1.0, 1.0)
    assert code == 0
    assert "unknown" in warning


def test_convert_units_flags_and_directions():
    conv = convert_dump(parse_c7_dump(DUMP))
    s0, s1, s2 = conv.segments
    assert (s0.track_id, s0.segment) == (1, 0)
    assert (s1.track_id, s1.segment) == (1, 1)  # step 2 starts where step 1 ends
    assert (s2.track_id, s2.segment) == (2, 0)
    assert s0.z0 == pytest.approx(3000.0)  # cm -> m
    assert s0.z1 == pytest.approx(2999.5)
    assert s0.path_length == pytest.approx(0.5)
    assert s0.t1 == pytest.approx(1.0)  # 1e-9 s -> 1 ns
    assert s0.uz == pytest.approx(-1.0)  # recorded wmean = 1 (downward) -> uz = -1
    assert s0.n0 == pytest.approx(1.0003)  # eta1 is n
    assert s0.flags == 1
    assert (s0.pdg, s2.pdg) == (11, 13)
    assert s0.e0 == pytest.approx(1.0) and s2.e1 == pytest.approx(3.0)
    assert check_segments(conv.segments) == []


def test_convert_emission_rows_and_substeps():
    conv = convert_dump(parse_c7_dump(DUMP))
    first = [b for b in conv.bunches if (b.track_id, b.segment) == (1, 0)]
    assert [b.substep for b in first] == [1, 2, 3]
    assert first[0].z == pytest.approx(2999.916666666667, rel=1e-12)
    assert first[0].t == pytest.approx(1.0 / 6.0, rel=1e-9)  # (k - 0.5)/3 ns
    assert first[0].photons == pytest.approx(0.9991152391551607)
    info = {(e["track_id"], e["segment"]): e for e in conv.segment_info}
    assert info[(1, 0)]["substeps"] == 3
    assert info[(1, 1)]["substeps"] == 1  # step 2 chains onto track 1 as segment 1


def test_cos_cone_equals_inverse_betan_and_is_azimuth_independent():
    dump = parse_c7_dump(DUMP)
    conv = convert_dump(dump)
    rows = [b for b in conv.bunches if (b.track_id, b.segment) == (1, 0)]
    betan = [b.betan for b in dump.steps[0].bunches]
    for row, bn in zip(rows, betan):
        assert row.cos_cone == pytest.approx(1.0 / bn, abs=1e-12)
    # three different azimuths, one cone angle
    assert len({round(r.cx, 6) for r in rows}) == 3
    assert conv.emission_extra["checks"]["max_abs_cos_cone_minus_inv_betan"] < 1e-12


def test_convert_records_c7_revision_and_hash(tmp_path):
    conv = convert_dump(parse_c7_dump(DUMP), c7_revision="911998f6")
    assert conv.segment_meta["source"]["code_revision"] == "911998f6"
    assert (
        conv.segment_meta["source"]["sha256"]
        == hashlib.sha256(DUMP.read_bytes()).hexdigest()
    )
    assert conv.segment_meta["atmosphere"]["file"] is None


def test_unknown_particle_warns_and_keeps_segment():
    text = _t_line(1, amass=1.0, charge=1.0) + "\n"
    conv = convert_dump(parse_c7_dump_text(text))
    assert conv.segments[0].pdg == 0
    assert any("unknown particle" in w for w in conv.warnings)


def test_chain_breaks_when_positions_do_not_continue():
    a = _t_line(1, zbeg=300000.0, zend=299950.0)
    b = _t_line(2, zbeg=299000.0, zend=298950.0)  # does not start where a ends
    conv = convert_dump(parse_c7_dump_text(a + "\n" + b + "\n"))
    assert [(s.track_id, s.segment) for s in conv.segments] == [(1, 0), (2, 0)]


def test_substep_outside_range_is_rejected():
    text = _t_line(1) + "\n" + _b_line(1, 4) + "\n"
    with pytest.raises(C7DumpError, match="outside"):
        convert_dump(parse_c7_dump_text(text))


def test_convert_to_dir_writes_readable_tables(tmp_path):
    written, warnings = convert_dump_to_dir(DUMP, tmp_path, c7_revision="911998f6")
    assert [p.name for p in written] == ["segments.csv", "emission-c7.csv"]
    segments, meta = read_segment_table(tmp_path / "segments.csv")
    assert len(segments) == 3
    assert meta["source"]["code_revision"] == "911998f6"
    table = read_emission_table(tmp_path / "emission-c7.csv")
    assert len(table.bunches) == 6
    assert table.segment_info[(1, 1, 0)]["substeps"] == 3
    assert warnings == []
