import json
import subprocess

import pytest

from corsika8_validation import htcondor
from corsika8_validation.execute import Env, block_dir

LEG = {
    "id": "legacy.g100-z20",
    "kind": "shower",
    "primary": "gamma",
    "energy_gev": 100,
    "zenith_deg": 20,
    "azimuth_deg": 0,
    "start": {"mode": "fixed_height", "height_m": 25000},
    "showers": 100,
    "block_size": 50,
    "inputs": {"mode": "legacy"},
}
SHORT = {**LEG, "id": "short.g10", "energy_gev": 10, "showers": 50}


@pytest.fixture
def env(tmp_path, monkeypatch):
    for key, sub in [
        ("C8VAL_WORKSPACE", "ws"),
        ("C8VAL_IMAGES", "img"),
        ("C8VAL_RAW", "raw"),
        ("C8VAL_TABLES", "tables"),
        ("C8VAL_PROPOSAL", "prop"),
    ]:
        monkeypatch.setenv(key, str(tmp_path / sub))
    return Env.from_environ()


def no_subprocess(*a, **k):
    raise AssertionError("subprocess must not run in tests")


def test_order_short_cases_first():
    ordered = htcondor.job_order([LEG, SHORT])
    assert [c["id"] for c in ordered] == ["short.g10", "legacy.g100-z20"]


def test_jobs_one_per_block_and_code(env):
    jobs = htcondor.jobs_for([LEG], ["c7", "c8"], {LEG["id"]: None})
    assert len(jobs) == 4  # 2 blocks x 2 codes
    jobs = htcondor.jobs_for([LEG], ["c7", "c8"], {LEG["id"]: 1})
    assert [(c, b) for _, c, b in jobs] == [("c7", 0), ("c8", 0)]


def test_render_submit_file(env):
    jobs = htcondor.jobs_for([LEG], ["c7", "c8"], {LEG["id"]: None})
    text = htcondor.render_submit(
        jobs,
        env=env,
        revision="rev1",
        template=htcondor.Env.from_environ().repo
        / "containers/htcondor"
        / htcondor.TEMPLATE,
    )
    assert text.count("\nqueue\n") == 4
    assert "universe = vanilla" in text
    assert "request_cpus = 1" in text
    assert f"executable = {env.repo}/containers/htcondor/block.sh" in text
    assert "arguments = legacy.g100-z20 c7 0 rev1" in text
    assert "arguments = legacy.g100-z20 c8 1 rev1" in text
    assert f"C8VAL_RAW={env.raw}" in text
    assert "should_transfer_files = NO" in text
    assert "{" not in text


def test_dry_run_prints_and_submits_nothing(env, tmp_path, monkeypatch, capsys):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(LEG))
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    rc = htcondor.main(
        ["--case", str(case), "--codes", "c7", "c8", "--revision", "rev1", "--dry-run"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("queue") == 4
    assert not env.raw.exists()  # nothing written


def test_only_missing_skips_done_blocks(env, tmp_path, monkeypatch, capsys):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(LEG))
    bd = block_dir(env, "rev1", LEG["id"], "c7", 0)
    bd.mkdir(parents=True)
    (bd / "provenance.json").write_text(json.dumps({"status": "done"}))
    (bd / "summary.parquet").write_bytes(b"x")
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    rc = htcondor.main(
        [
            "--case",
            str(case),
            "--codes",
            "c7",
            "c8",
            "--revision",
            "rev1",
            "--only-missing",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out.count("queue") == 3


def test_submit_without_condor_writes_file_only(env, tmp_path, monkeypatch, capsys):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(LEG))
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(htcondor.shutil, "which", lambda name: None)
    assert htcondor.main(["--case", str(case), "--revision", "rev1"]) == 0
    assert "condor_submit not found here" in capsys.readouterr().out
