"""Apptainer arguments and image resolution of the block executor."""

import json

import pytest

from corsika8_validation.cards import BlockInputs
from corsika8_validation.execute import (
    DEV_BINARY_IN_BUILD,
    DEV_BUILD,
    DEV_SRC,
    Env,
    ExecuteError,
    apptainer_args,
    image_info,
)


def _env(tmp_path):
    return Env(
        repo=tmp_path / "repo",
        workspace=tmp_path,
        images=tmp_path / "images",
        raw=tmp_path / "raw",
        tables=tmp_path / "tables",
        proposal=tmp_path / "proposal",
    )


def _c8_inputs():
    return BlockInputs(
        family="c8",
        case_id="x.y",
        block=0,
        seed=1,
        shower_ids=range(2),
        binary="/opt/corsika8/bin/c8_air_shower",
        argv=["-E", "100"],
    )


def test_c8_image_runs_installed_binary(tmp_path):
    args = apptainer_args(_env(tmp_path), _c8_inputs(), tmp_path / "bd", "c8.sif")
    i = args.index("c8.sif")
    assert args[i + 1 :] == ["/opt/corsika8/bin/c8_air_shower", "-E", "100"]
    assert not any(DEV_BUILD in a for a in args[:i])


def test_c8_dev_build_binds_tree_and_runs_build_binary(tmp_path):
    dev = tmp_path / "dev"
    args = apptainer_args(
        _env(tmp_path), _c8_inputs(), tmp_path / "bd", "c8.sif", str(dev)
    )
    i = args.index("c8.sif")
    assert f"{dev}/src:{DEV_SRC}:ro" in args[:i]
    assert f"{dev}/build:{DEV_BUILD}:ro" in args[:i]
    assert args[i + 1 :] == [f"{DEV_BUILD}/{DEV_BINARY_IN_BUILD}", "-E", "100"]


def _images(env, entry):
    env.images.mkdir(parents=True, exist_ok=True)
    (env.images / "c8.sif").write_bytes(b"image")
    (env.repo / "containers").mkdir(parents=True, exist_ok=True)
    (env.repo / "containers" / "images.json").write_text(
        json.dumps({"revisions": {"rev": {"c8": entry}}})
    )


def test_image_info_records_dev_build(tmp_path):
    env = _env(tmp_path)
    dev = tmp_path / "dev"
    (dev / "build" / DEV_BINARY_IN_BUILD).parent.mkdir(parents=True)
    (dev / "build" / DEV_BINARY_IN_BUILD).write_bytes(b"binary")
    _images(env, {"path": "c8.sif", "dev_build": str(dev)})
    info = image_info(env, "rev", "c8")
    assert info["dev_build"] == str(dev)
    assert len(info["dev_binary_sha256"]) == 64


def test_image_info_rejects_missing_dev_binary(tmp_path):
    env = _env(tmp_path)
    _images(env, {"path": "c8.sif", "dev_build": str(tmp_path / "missing")})
    with pytest.raises(ExecuteError):
        image_info(env, "rev", "c8")


def test_extra_argv_is_appended_to_c8_apptainer_args(tmp_path):
    env = _env(tmp_path)
    _images(env, {"path": "c8.sif", "extra_argv": ["--cher-direction", "arc"]})
    info = image_info(env, "rev", "c8")
    assert info["extra_argv"] == ["--cher-direction", "arc"]
    inputs = _c8_inputs()
    inputs.argv = [*inputs.argv, *info["extra_argv"]]
    args = apptainer_args(env, inputs, tmp_path / "bd", "c8.sif")
    assert args[-6:] == [
        "c8.sif",
        "/opt/corsika8/bin/c8_air_shower",
        "-E",
        "100",
        "--cher-direction",
        "arc",
    ]


def test_extra_argv_absent_gives_empty_list(tmp_path):
    env = _env(tmp_path)
    _images(env, {"path": "c8.sif"})
    assert image_info(env, "rev", "c8")["extra_argv"] == []


@pytest.mark.parametrize("value", ["--cher-direction arc", 3, ["--ok", 1]])
def test_extra_argv_must_be_list_of_str(tmp_path, value):
    env = _env(tmp_path)
    _images(env, {"path": "c8.sif", "extra_argv": value})
    with pytest.raises(ExecuteError):
        image_info(env, "rev", "c8")


def test_extra_argv_rejected_for_c7(tmp_path):
    env = _env(tmp_path)
    env.images.mkdir(parents=True, exist_ok=True)
    (env.images / "c7.sif").write_bytes(b"image")
    (env.repo / "containers").mkdir(parents=True, exist_ok=True)
    (env.repo / "containers" / "images.json").write_text(
        json.dumps(
            {
                "revisions": {
                    "rev": {
                        "c7": {
                            "path": "c7.sif",
                            "extra_argv": ["--cher-direction", "arc"],
                        }
                    }
                }
            }
        )
    )
    with pytest.raises(ExecuteError):
        image_info(env, "rev", "c7")
