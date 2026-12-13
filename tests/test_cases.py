"""Tests for case and suite loading, validation and command expansion."""

import copy
import json
from pathlib import Path

import pytest

from corsika8_validation.cases import (
    ConfigError,
    expand_command,
    load_case,
    load_suite,
    validate_case,
)

SHOWER = {
    "id": "shower.gamma-100gev",
    "name": "Gamma 100 GeV",
    "stage": 1,
    "kind": "shower",
    "description": "Cherenkov density for vertical gamma showers.",
    "requires": ["c8-image", "corsika-fixture"],
    "inputs": {"mode": "legacy"},
    "primary": "gamma",
    "energy_gev": 100,
    "zenith_deg": 20,
    "azimuth_deg": 0,
    "start": {"mode": "fixed_height", "height_m": 25000},
    "showers": 1000,
    "block_size": 50,
    "telescopes": {"x_m": [0, 50], "y_m": [0, 0], "z_m": 12.5, "radius_m": 12.5},
    "reuse": {"n": 1, "radius_m": 0},
    "overrides": {},
    "analysis": {"radial_edges_m": [0, 75, 125], "azimuth_bins": 1},
    "gates": [
        {
            "metric": "density_ratio",
            "select": {"r_max_m": 300},
            "kind": "ratio",
            "tol": 0.1,
            "unit": "1",
        }
    ],
    "record": [{"metric": "photons_total"}],
    "commands": [
        {
            "name": "run",
            "argv": ["{python}", "-c", "pass", "{out}", "{raw}", "{repo}", "{case}"],
        }
    ],
}


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_valid_shower_case_gets_defaults():
    case = validate_case(SHOWER)
    assert case["id"] == "shower.gamma-100gev"
    assert case["commands"][0]["name"] == "run"
    assert case["requires"] == ["c8-image", "corsika-fixture"]


def test_defaults_for_optional_lists():
    data = copy.deepcopy(SHOWER)
    for key in ("requires", "commands", "record"):
        data.pop(key)
    case = validate_case(data)
    assert case["requires"] == []
    assert case["commands"] == []
    assert case["record"] == []


def test_missing_common_key_is_named():
    data = copy.deepcopy(SHOWER)
    del data["description"]
    with pytest.raises(ConfigError, match="missing key.*description"):
        validate_case(data)


def test_missing_kind_specific_key_is_named():
    data = copy.deepcopy(SHOWER)
    del data["primary"]
    with pytest.raises(ConfigError, match="kind 'shower' requires.*primary"):
        validate_case(data)


def test_unknown_kind_is_rejected():
    data = copy.deepcopy(SHOWER)
    data["kind"] = "spectrum"
    with pytest.raises(ConfigError, match="unknown kind 'spectrum'"):
        validate_case(data)


def test_unknown_primary_and_start_mode_are_rejected():
    data = copy.deepcopy(SHOWER)
    data["primary"] = "kaon"
    with pytest.raises(ConfigError, match="unknown primary"):
        validate_case(data)
    data = copy.deepcopy(SHOWER)
    data["start"] = {"mode": "random"}
    with pytest.raises(ConfigError, match="unknown start mode"):
        validate_case(data)


def test_fixed_depth_needs_depth_and_height():
    data = copy.deepcopy(SHOWER)
    data["start"] = {"mode": "fixed_depth", "depth_gcm2": 600}
    with pytest.raises(ConfigError, match="height_m"):
        validate_case(data)


def test_bad_id_and_stage_are_rejected():
    data = copy.deepcopy(SHOWER)
    data["id"] = "noname"
    with pytest.raises(ConfigError, match="<group>.<name>"):
        validate_case(data)
    data = copy.deepcopy(SHOWER)
    data["stage"] = 5
    with pytest.raises(ConfigError, match="stage"):
        validate_case(data)


def test_gate_validation():
    data = copy.deepcopy(SHOWER)
    data["gates"][0]["kind"] = "chi2"
    with pytest.raises(ConfigError, match="unknown gate kind 'chi2'"):
        validate_case(data)

    data = copy.deepcopy(SHOWER)
    data["gates"][0]["tol"] = -0.1
    with pytest.raises(ConfigError, match="tol"):
        validate_case(data)

    data = copy.deepcopy(SHOWER)
    data["gates"] = [{"metric": "count", "kind": "exact", "tol": 2}]
    with pytest.raises(ConfigError, match="expected"):
        validate_case(data)


def test_case_needs_gates_or_record():
    data = copy.deepcopy(SHOWER)
    data["gates"] = []
    data["record"] = []
    with pytest.raises(ConfigError, match="at least one gate or record"):
        validate_case(data)


def test_command_validation():
    data = copy.deepcopy(SHOWER)
    data["commands"] = [{"name": "a", "argv": []}]
    with pytest.raises(ConfigError, match="argv"):
        validate_case(data)
    data = copy.deepcopy(SHOWER)
    data["commands"] = [{"name": "a", "argv": ["x"]}, {"name": "a", "argv": ["y"]}]
    with pytest.raises(ConfigError, match="duplicate name"):
        validate_case(data)


def test_replay_and_build_and_response_kinds():
    replay = {
        "id": "replay.segments",
        "name": "Replay",
        "stage": 2,
        "kind": "replay",
        "description": "d",
        "segments": "fixtures/segments/a.csv",
        "emitters": ["c8", "reference"],
        "record": [{"metric": "yield"}],
    }
    assert validate_case(replay)["kind"] == "replay"
    with pytest.raises(ConfigError, match="unknown emitter"):
        validate_case({**replay, "emitters": ["c9"]})
    build = {
        "id": "build.generic-vs-opt",
        "name": "Build",
        "stage": 1,
        "kind": "build",
        "description": "d",
        "gates": [{"metric": "m", "kind": "difference", "tol": 0.01}],
    }
    assert validate_case(build)["kind"] == "build"
    response = {
        "id": "response.one",
        "name": "Response",
        "stage": 4,
        "kind": "response",
        "description": "d",
        "samples": ["shower.gamma-100gev"],
        "obdeect": {"config": "x"},
        "record": [{"metric": "m"}],
    }
    assert validate_case(response)["kind"] == "response"
    with pytest.raises(ConfigError, match="samples"):
        validate_case({**response, "samples": []})


def test_expand_command_replaces_known_placeholders_only():
    argv = [
        "{python}",
        "-m",
        "x",
        "--out={out}",
        "--raw",
        "{raw}",
        "{repo}",
        "{case}",
        "{other}",
        "{}",
    ]
    expanded = expand_command(
        argv,
        python="/usr/bin/python3",
        case="/c/a.json",
        out="/o/a",
        raw="/raw",
        repo="/repo",
    )
    assert expanded == [
        "/usr/bin/python3",
        "-m",
        "x",
        "--out=/o/a",
        "--raw",
        "/raw",
        "/repo",
        "/c/a.json",
        "{other}",
        "{}",
    ]


def test_load_case_reads_file_and_stores_absolute_path(tmp_path):
    path = _write(tmp_path / "cases" / "shower" / "a.json", SHOWER)
    case = load_case(path)
    assert case["_path"] == str(path.resolve())


def test_load_case_reports_unreadable_and_invalid_json(tmp_path):
    with pytest.raises(ConfigError, match="cannot read case"):
        load_case(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read case"):
        load_case(bad)


def test_load_suite_resolves_paths_relative_to_suite(tmp_path):
    _write(tmp_path / "cases" / "shower" / "a.json", SHOWER)
    second = copy.deepcopy(SHOWER)
    second["id"] = "shower.second"
    _write(tmp_path / "cases" / "shower" / "b.json", second)
    suite_path = _write(
        tmp_path / "suites" / "s.json",
        {
            "id": "smoke",
            "cases": ["../cases/shower/a.json", "../cases/shower/b.json"],
        },
    )
    suite = load_suite(suite_path)
    assert suite["id"] == "smoke"
    assert [c["id"] for c in suite["cases"]] == ["shower.gamma-100gev", "shower.second"]


def test_load_suite_missing_case_and_duplicate_ids(tmp_path):
    _write(tmp_path / "cases" / "a.json", SHOWER)
    missing = _write(tmp_path / "s1.json", {"id": "s", "cases": ["cases/nope.json"]})
    with pytest.raises(ConfigError, match="case file not found"):
        load_suite(missing)
    dup = _write(
        tmp_path / "s2.json", {"id": "s", "cases": ["cases/a.json", "cases/a.json"]}
    )
    with pytest.raises(ConfigError, match="duplicate case id"):
        load_suite(dup)


def test_load_suite_requires_keys(tmp_path):
    path = _write(tmp_path / "s.json", {"cases": []})
    with pytest.raises(ConfigError, match="missing key.*id"):
        load_suite(path)
