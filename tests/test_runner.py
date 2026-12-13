"""Runner tests with tiny fake cases (commands are ``{python} -c ...`` writing metrics.json)."""

import json
from pathlib import Path

from corsika8_validation.runner import run_case, run_suite

WRITE_METRICS = (
    "import json,sys; json.dump(json.loads(sys.argv[2]), open(sys.argv[1], 'w'))"
)


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _repo(tmp_path: Path) -> Path:
    """A fake repository with an image manifest pointing at an existing .sif file."""
    repo = tmp_path / "repo"
    sif = tmp_path / "analysis.sif"
    sif.write_bytes(b"fake")
    _write_json(
        repo / "containers" / "images.json",
        {
            "images": {
                "c8-image": {"path": str(sif), "sha256": "0"},
                "c8-absent": {"path": str(tmp_path / "absent.sif")},
            },
        },
    )
    data = tmp_path / "fixture.csv"
    data.write_text("a,b\n", encoding="utf-8")
    _write_json(
        repo / "fixtures" / "inputs.json",
        {
            "inputs": {
                "segments-ok": {"path": str(data)},
                "segments-missing": {"path": str(tmp_path / "gone.csv")},
            },
        },
    )
    return repo


def _metrics_command(metrics, name="metrics"):
    return {
        "name": name,
        "argv": [
            "{python}",
            "-c",
            WRITE_METRICS,
            "{out}/metrics.json",
            json.dumps(metrics),
        ],
    }


def _case(
    tmp_path,
    cid="test.fake",
    gates=None,
    record=None,
    commands=None,
    requires=None,
    metrics=None,
):
    case = {
        "id": cid,
        "name": f"Fake {cid}",
        "stage": 1,
        "kind": "build",
        "description": "synthetic runner test",
        "requires": requires or [],
        "commands": commands
        if commands is not None
        else ([_metrics_command(metrics)] if metrics is not None else []),
    }
    if gates is not None:
        case["gates"] = gates
    if record is not None:
        case["record"] = record
    return _write_json(tmp_path / "cases" / f"{cid}.json", case)


def _row(value, lo=None, hi=None, **bin_):
    row = {
        "metric": "ratio",
        "bin": {"r_lo_m": 0, "r_hi_m": 75, **bin_},
        "value": value,
    }
    if lo is not None:
        row.update(lo=lo, hi=hi)
    return row


RATIO_GATE = [{"metric": "ratio", "kind": "ratio", "tol": 0.1}]


def _result(out: Path, cid: str) -> dict:
    return json.loads((out / cid / "result.json").read_text(encoding="utf-8"))


def test_pass_writes_result_summary_and_logs(tmp_path):
    repo = _repo(tmp_path)
    case = _case(tmp_path, gates=RATIO_GATE, metrics=[_row(1.0, 0.98, 1.02)])
    out = tmp_path / "out"
    summary = run_case(case, out, repo=repo)
    assert summary["overall"] == "PASS"
    assert summary["exit_code"] == 0
    assert (out / "summary.json").is_file()
    result = _result(out, "test.fake")
    assert result["status"] == "PASS"
    assert result["gates"][0]["status"] == "PASS"
    assert (out / "test.fake" / "logs" / "metrics.log").is_file()
    assert (out / "test.fake" / "metrics.json").is_file()


def test_fail_gives_exit_1(tmp_path):
    repo = _repo(tmp_path)
    case = _case(tmp_path, gates=RATIO_GATE, metrics=[_row(1.25, 1.2, 1.3)])
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "FAIL"
    assert summary["exit_code"] == 1


def test_inconclusive_gives_exit_4(tmp_path):
    repo = _repo(tmp_path)
    case = _case(tmp_path, gates=RATIO_GATE, metrics=[_row(1.08, 1.05, 1.2)])
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "INCONCLUSIVE"
    assert summary["exit_code"] == 4


def test_unmatched_gate_is_error(tmp_path):
    repo = _repo(tmp_path)
    gates = [{"metric": "other", "kind": "ratio", "tol": 0.1}]
    case = _case(tmp_path, gates=gates, metrics=[_row(1.0, 0.99, 1.01)])
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "ERROR"
    assert summary["exit_code"] == 2


def test_missing_image_is_blocked_and_commands_do_not_run(tmp_path):
    repo = _repo(tmp_path)
    marker = tmp_path / "ran.txt"
    commands = [
        {"name": "touch", "argv": ["{python}", "-c", f"open(r'{marker}', 'w').close()"]}
    ]
    case = _case(tmp_path, gates=RATIO_GATE, requires=["c8-absent"], commands=commands)
    out = tmp_path / "out"
    summary = run_case(case, out, repo=repo)
    assert summary["overall"] == "BLOCKED"
    assert summary["exit_code"] == 3
    assert not marker.exists()
    result = _result(out, "test.fake")
    assert "c8-absent" in result["message"]
    assert result["requirements"][0]["ok"] is False


def test_unknown_requirement_is_blocked(tmp_path):
    repo = _repo(tmp_path)
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        requires=["no-such-key"],
        metrics=[_row(1.0, 0.99, 1.01)],
    )
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "BLOCKED"
    assert "no-such-key" in _result(tmp_path / "out", "test.fake")["message"]


def test_present_image_and_fixture_satisfy_requirements(tmp_path):
    repo = _repo(tmp_path)
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        requires=["c8-image", "segments-ok"],
        metrics=[_row(1.0, 0.99, 1.01)],
    )
    assert run_case(case, tmp_path / "out", repo=repo)["overall"] == "PASS"


def test_missing_fixture_file_is_blocked(tmp_path):
    repo = _repo(tmp_path)
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        requires=["segments-missing"],
        metrics=[_row(1.0, 0.99, 1.01)],
    )
    assert run_case(case, tmp_path / "out", repo=repo)["overall"] == "BLOCKED"


def test_command_exit_3_is_blocked(tmp_path):
    repo = _repo(tmp_path)
    commands = [
        {"name": "probe", "argv": ["{python}", "-c", "import sys; sys.exit(3)"]}
    ]
    case = _case(tmp_path, gates=RATIO_GATE, commands=commands)
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "BLOCKED"


def test_command_failure_is_error_and_stops_sequence(tmp_path):
    repo = _repo(tmp_path)
    marker = tmp_path / "second.txt"
    commands = [
        {"name": "first", "argv": ["{python}", "-c", "import sys; sys.exit(1)"]},
        {
            "name": "second",
            "argv": ["{python}", "-c", f"open(r'{marker}', 'w').close()"],
        },
    ]
    case = _case(tmp_path, gates=RATIO_GATE, commands=commands)
    out = tmp_path / "out"
    summary = run_case(case, out, repo=repo)
    assert summary["overall"] == "ERROR"
    assert not marker.exists()
    assert "first" in _result(out, "test.fake")["message"]


def test_missing_metrics_file_is_error(tmp_path):
    repo = _repo(tmp_path)
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        commands=[{"name": "noop", "argv": ["{python}", "-c", "pass"]}],
    )
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "ERROR"


def test_blocked_metrics_file_is_blocked(tmp_path):
    repo = _repo(tmp_path)
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        commands=[_metrics_command({"blocked": "no photons table"})],
    )
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "BLOCKED"
    assert "no photons table" in _result(tmp_path / "out", "test.fake")["message"]


def test_invalid_metric_rows_are_error(tmp_path):
    repo = _repo(tmp_path)
    case = _case(tmp_path, gates=RATIO_GATE, metrics={"not": "a list"})
    summary = run_case(case, tmp_path / "out", repo=repo)
    assert summary["overall"] == "ERROR"


def test_record_only_case_is_recorded(tmp_path):
    repo = _repo(tmp_path)
    record = [{"metric": "ratio", "select": {"r_max_m": 100}}]
    case = _case(tmp_path, record=record, metrics=[_row(0.7, 0.69, 0.71)])
    out = tmp_path / "out"
    summary = run_case(case, out, repo=repo)
    assert summary["overall"] == "RECORDED"
    assert summary["exit_code"] == 0
    recorded = _result(out, "test.fake")["recorded"]
    assert recorded[0]["value"] == 0.7
    assert recorded[0]["status"] == "RECORDED"


def test_record_without_match_is_error(tmp_path):
    repo = _repo(tmp_path)
    case = _case(tmp_path, record=[{"metric": "absent"}], metrics=[_row(1.0)])
    assert run_case(case, tmp_path / "out", repo=repo)["overall"] == "ERROR"


def test_stale_outputs_are_removed_before_run(tmp_path):
    repo = _repo(tmp_path)
    out = tmp_path / "out"
    stale = out / "test.fake" / "metrics.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps([_row(1.0, 0.99, 1.01)]), encoding="utf-8")
    case = _case(
        tmp_path,
        gates=RATIO_GATE,
        commands=[{"name": "noop", "argv": ["{python}", "-c", "pass"]}],
    )
    assert run_case(case, out, repo=repo)["overall"] == "ERROR"


def test_suite_run_collects_worst_status(tmp_path):
    repo = _repo(tmp_path)
    _case(tmp_path, cid="test.good", gates=RATIO_GATE, metrics=[_row(1.0, 0.99, 1.01)])
    _case(tmp_path, cid="test.bad", gates=RATIO_GATE, metrics=[_row(1.5, 1.4, 1.6)])
    suite = _write_json(
        tmp_path / "suites" / "fake.json",
        {
            "id": "fake",
            "cases": ["../cases/test.good.json", "../cases/test.bad.json"],
        },
    )
    out = tmp_path / "out"
    summary = run_suite(suite, out, repo=repo)
    assert summary["suite"] == "fake"
    assert summary["overall"] == "FAIL"
    assert summary["exit_code"] == 1
    statuses = {entry["id"]: entry["status"] for entry in summary["cases"]}
    assert statuses == {"test.good": "PASS", "test.bad": "FAIL"}
    on_disk = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["overall"] == "FAIL"
    assert (out / "test.bad" / "result.json").is_file()


def test_gate_selection_reports_each_matched_bin(tmp_path):
    repo = _repo(tmp_path)
    gates = [
        {"metric": "ratio", "kind": "ratio", "tol": 0.1, "select": {"r_max_m": 300}}
    ]
    metrics = [
        _row(1.0, 0.99, 1.01, r_lo_m=0, r_hi_m=75),
        _row(1.0, 0.99, 1.01, r_lo_m=75, r_hi_m=125),
        _row(3.0, 2.9, 3.1, r_lo_m=300, r_hi_m=350),
    ]
    case = _case(tmp_path, gates=gates, metrics=metrics)
    out = tmp_path / "out"
    assert run_case(case, out, repo=repo)["overall"] == "PASS"
    assert len(_result(out, "test.fake")["gates"][0]["bins"]) == 2
