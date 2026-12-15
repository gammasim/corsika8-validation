"""Case and suite configuration: loading, validation and command expansion.

The JSON contract is documented in docs/design.md.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_RAW = "/lustre/fs24/group/cta/users/maierg/corsika8/raw"

KINDS = ("shower", "replay", "build", "response", "tracks")
PRIMARIES = ("gamma", "electron", "positron", "mu-", "mu+", "proton")
START_MODES = ("fixed_height", "fixed_depth", "production")
INPUT_MODES = ("legacy", "site")
SITES = ("North", "South")
EMITTERS = ("c7-dump", "c8", "reference")
GATE_KINDS = ("ratio", "difference", "exact")
PLACEHOLDERS = ("python", "case", "out", "raw", "repo")

COMMON_REQUIRED = ("id", "name", "stage", "kind", "description")
KIND_REQUIRED = {
    "shower": (
        "inputs",
        "primary",
        "energy_gev",
        "zenith_deg",
        "azimuth_deg",
        "start",
        "showers",
        "block_size",
        "telescopes",
        "reuse",
        "analysis",
    ),
    "replay": ("segments", "emitters"),
    "build": (),
    "response": ("samples", "obdeect"),
    "tracks": (),
}
ID_RE = re.compile(r"^[A-Za-z0-9_+-]+(\.[A-Za-z0-9_+-]+)+$")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")


class ConfigError(ValueError):
    """Raised when a case or suite violates the JSON contract."""


def raw_dir() -> str:
    """Raw output directory: ``C8VAL_RAW`` or the project default."""
    return os.environ.get("C8VAL_RAW", DEFAULT_RAW)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise ConfigError(f"{where}: {message}")


def _non_empty_str(value: Any, where: str) -> None:
    _check(
        isinstance(value, str) and value.strip() != "",
        where,
        "expected a non-empty string",
    )


def _number(value: Any, where: str, positive: bool = False) -> None:
    _check(_is_number(value), where, "expected a finite number")
    if positive:
        _check(value > 0, where, "expected a positive number")


def _dict(value: Any, where: str) -> None:
    _check(isinstance(value, dict), where, "expected an object")


def _validate_shower(case: dict[str, Any], where: str) -> None:
    _check(
        case["primary"] in PRIMARIES,
        f"{where}.primary",
        f"unknown primary {case['primary']!r}, expected one of {', '.join(PRIMARIES)}",
    )
    _number(case["energy_gev"], f"{where}.energy_gev", positive=True)
    _number(case["zenith_deg"], f"{where}.zenith_deg")
    _number(case["azimuth_deg"], f"{where}.azimuth_deg")
    for key in ("showers", "block_size"):
        _check(
            _is_int(case[key]) and case[key] >= 1,
            f"{where}.{key}",
            "expected an integer >= 1",
        )

    inputs = case["inputs"]
    _dict(inputs, f"{where}.inputs")
    _check(
        inputs.get("mode") in INPUT_MODES,
        f"{where}.inputs.mode",
        f"expected one of {', '.join(INPUT_MODES)}",
    )
    if inputs["mode"] == "site":
        _check(
            inputs.get("site") in SITES,
            f"{where}.inputs.site",
            f"expected one of {', '.join(SITES)}",
        )
        _non_empty_str(inputs.get("model_version"), f"{where}.inputs.model_version")

    start = case["start"]
    _dict(start, f"{where}.start")
    mode = start.get("mode")
    _check(
        mode in START_MODES,
        f"{where}.start.mode",
        f"unknown start mode {mode!r}, expected one of {', '.join(START_MODES)}",
    )
    if mode == "fixed_height":
        _number(start.get("height_m"), f"{where}.start.height_m")
    elif mode == "fixed_depth":
        _number(start.get("depth_gcm2"), f"{where}.start.depth_gcm2")
        if (case.get("inputs") or {}).get("mode", "legacy") == "legacy":
            _number(start.get("height_m"), f"{where}.start.height_m")

    _dict(case["telescopes"], f"{where}.telescopes")
    _dict(case["reuse"], f"{where}.reuse")
    _dict(case["analysis"], f"{where}.analysis")
    if "overrides" in case:
        _dict(case["overrides"], f"{where}.overrides")


def _validate_replay(case: dict[str, Any], where: str) -> None:
    _non_empty_str(case["segments"], f"{where}.segments")
    emitters = case["emitters"]
    _check(
        isinstance(emitters, list) and emitters,
        f"{where}.emitters",
        "expected a non-empty list",
    )
    for emitter in emitters:
        _check(
            emitter in EMITTERS,
            f"{where}.emitters",
            f"unknown emitter {emitter!r}, expected one of {', '.join(EMITTERS)}",
        )


def _validate_response(case: dict[str, Any], where: str) -> None:
    samples = case["samples"]
    _check(
        isinstance(samples, list) and samples,
        f"{where}.samples",
        "expected a non-empty list of case ids",
    )
    for sample in samples:
        _non_empty_str(sample, f"{where}.samples")
    _dict(case["obdeect"], f"{where}.obdeect")


def _validate_commands(value: Any, where: str) -> None:
    _check(isinstance(value, list), where, "expected a list")
    names: set[str] = set()
    for index, command in enumerate(value):
        here = f"{where}[{index}]"
        _dict(command, here)
        _non_empty_str(command.get("name"), f"{here}.name")
        _check(
            command["name"] not in names,
            f"{here}.name",
            f"duplicate name {command['name']!r}",
        )
        names.add(command["name"])
        argv = command.get("argv")
        _check(
            isinstance(argv, list) and argv,
            f"{here}.argv",
            "expected a non-empty list of strings",
        )
        for arg in argv:
            _check(isinstance(arg, str), f"{here}.argv", "all entries must be strings")


def _validate_select(select: Any, where: str) -> None:
    _check(
        select is None or isinstance(select, dict),
        f"{where}.select",
        "expected an object",
    )


def _validate_gates(value: Any, where: str) -> None:
    _check(isinstance(value, list), where, "expected a list")
    for index, gate in enumerate(value):
        here = f"{where}[{index}]"
        _dict(gate, here)
        _non_empty_str(gate.get("metric"), f"{here}.metric")
        kind = gate.get("kind")
        _check(
            kind in GATE_KINDS,
            f"{here}.kind",
            f"unknown gate kind {kind!r}, expected one of {', '.join(GATE_KINDS)}",
        )
        tol = gate.get("tol")
        _check(_is_number(tol) and tol >= 0, f"{here}.tol", "expected a number >= 0")
        _validate_select(gate.get("select"), here)
        if kind == "exact":
            _number(gate.get("expected"), f"{here}.expected")
        if "unit" in gate:
            _check(isinstance(gate["unit"], str), f"{here}.unit", "expected a string")


def _validate_record(value: Any, where: str) -> None:
    _check(isinstance(value, list), where, "expected a list")
    for index, entry in enumerate(value):
        here = f"{where}[{index}]"
        _dict(entry, here)
        _non_empty_str(entry.get("metric"), f"{here}.metric")
        _validate_select(entry.get("select"), here)


def validate_case(data: Any, where: str = "case") -> dict[str, Any]:
    """Validate a case mapping and return a copy with defaults filled in."""
    _check(isinstance(data, dict), where, "top level must be a JSON object")
    missing = [key for key in COMMON_REQUIRED if key not in data]
    _check(not missing, where, "missing key(s) " + ", ".join(missing))

    case = dict(data)
    case_id = case["id"]
    _check(
        isinstance(case_id, str) and ID_RE.match(case_id) is not None,
        f"{where}.id",
        f"expected '<group>.<name>' with letters, digits, '_', '+', '-', got {case_id!r}",
    )
    where = f"{where} ({case_id})"
    _non_empty_str(case["name"], f"{where}.name")
    _non_empty_str(case["description"], f"{where}.description")
    stage = case["stage"]
    _check(
        _is_int(stage) and 1 <= stage <= 4, f"{where}.stage", "expected an integer 1-4"
    )

    kind = case["kind"]
    _check(
        kind in KINDS,
        f"{where}.kind",
        f"unknown kind {kind!r}, expected one of {', '.join(KINDS)}",
    )
    missing = [key for key in KIND_REQUIRED[kind] if key not in case]
    _check(not missing, where, f"kind {kind!r} requires " + ", ".join(missing))
    if kind == "shower":
        _validate_shower(case, where)
    elif kind == "replay":
        _validate_replay(case, where)
    elif kind == "response":
        _validate_response(case, where)

    case["requires"] = case.get("requires", [])
    _check(isinstance(case["requires"], list), f"{where}.requires", "expected a list")
    for key in case["requires"]:
        _non_empty_str(key, f"{where}.requires")
    case["commands"] = case.get("commands", [])
    _validate_commands(case["commands"], f"{where}.commands")
    case["gates"] = case.get("gates", [])
    _validate_gates(case["gates"], f"{where}.gates")
    case["record"] = case.get("record", [])
    _validate_record(case["record"], f"{where}.record")
    _check(
        bool(case["gates"] or case["record"]),
        where,
        "a case needs at least one gate or record entry",
    )
    return case


def expand_command(
    argv: list[str], *, python: str, case: str, out: str, raw: str, repo: str
) -> list[str]:
    """Replace the known placeholders ({python} {case} {out} {raw} {repo}) in each argument,
    then expand environment variables such as ``${C8VAL_FIXTURES}``."""
    values = {"python": python, "case": case, "out": out, "raw": raw, "repo": repo}
    return [
        os.path.expandvars(_PLACEHOLDER_RE.sub(lambda m: str(values[m.group(1)]), arg))
        for arg in argv
    ]


def load_case(path: str | Path) -> dict[str, Any]:
    """Load and validate one case file; the absolute path is stored as ``_path``."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read case {path}: {exc}") from exc
    case = validate_case(data, where=str(path))
    case["_path"] = str(path.resolve())
    return case


def load_suite(path: str | Path) -> dict[str, Any]:
    """Load a suite file and its cases. Case paths are relative to the suite file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read suite {path}: {exc}") from exc
    _check(isinstance(data, dict), str(path), "top level must be a JSON object")
    missing = [key for key in ("id", "cases") if key not in data]
    _check(not missing, str(path), "missing key(s) " + ", ".join(missing))
    _non_empty_str(data["id"], f"{path}: id")
    _check(
        isinstance(data["cases"], list) and data["cases"],
        f"{path}: cases",
        "expected a non-empty list of case paths",
    )

    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel in data["cases"]:
        _non_empty_str(rel, f"{path}: cases")
        case_path = (path.parent / rel).resolve()
        if not case_path.is_file():
            raise ConfigError(f"{path}: case file not found: {case_path}")
        case = load_case(case_path)
        if case["id"] in seen:
            raise ConfigError(f"{path}: duplicate case id {case['id']!r}")
        seen.add(case["id"])
        cases.append(case)
    return {"id": data["id"], "path": str(path.resolve()), "cases": cases}
