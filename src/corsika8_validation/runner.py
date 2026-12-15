"""Run validation cases: requirements, commands, metrics, gates and result files.

Layout of an output directory: ``<out>/<case_id>/`` with ``logs/``, ``metrics.json``
(written by the case commands) and ``result.json``, plus ``<out>/summary.json``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import gates
from .cases import ConfigError, expand_command, load_case, load_suite, raw_dir
from .gates import BLOCKED, ERROR, EXIT_CODES, PASS, RECORDED, worst


def find_repo(start: str | Path) -> Path:
    """Nearest ancestor holding ``pyproject.toml`` and ``docs/design.md``; else the cwd."""
    path = Path(start).resolve()
    for parent in [path, *path.parents]:
        if (parent / "pyproject.toml").is_file() and (
            parent / "docs" / "design.md"
        ).is_file():
            return parent
    return Path.cwd()


def _load_manifest(path: Path, wrapper: str) -> dict[str, Any]:
    """Entries of a manifest such as containers/images.json (optionally under ``wrapper``)."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a JSON object")
    inner = data.get(wrapper)
    return inner if isinstance(inner, dict) else data


def check_requirements(requires: list[str], repo: Path) -> list[dict[str, Any]]:
    """Check each requirement key against containers/images.json and fixtures/inputs.json."""
    images = _load_manifest(repo / "containers" / "images.json", "images")
    inputs = _load_manifest(repo / "fixtures" / "inputs.json", "inputs")
    rows: list[dict[str, Any]] = []
    for key in requires:
        if key in images:
            kind, entry = "image", images[key]
        elif key in inputs:
            kind, entry = "fixture", inputs[key]
        else:
            rows.append(
                {
                    "key": key,
                    "ok": False,
                    "detail": "not listed in containers/images.json or fixtures/inputs.json",
                }
            )
            continue
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path:
            rows.append(
                {"key": key, "kind": kind, "ok": False, "detail": "no path recorded"}
            )
            continue
        resolved = Path(os.path.expandvars(path))
        if not resolved.is_absolute():
            resolved = repo / resolved
        ok = resolved.exists()
        rows.append(
            {
                "key": key,
                "kind": kind,
                "path": str(resolved),
                "ok": ok,
                "detail": str(resolved) if ok else f"missing: {resolved}",
            }
        )
    return rows


def _run_commands(
    case: dict[str, Any], repo: Path, out: Path, rows: list[dict[str, Any]]
) -> tuple[str | None, str]:
    """Run commands in order, stopping at the first non-zero exit. None means all succeeded."""
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for command in case["commands"]:
        name = command["name"]
        argv = expand_command(
            command["argv"],
            python=sys.executable,
            case=case["_path"],
            out=str(out),
            raw=raw_dir(),
            repo=str(repo),
        )
        log = logs / f"{name}.log"
        row: dict[str, Any] = {
            "name": name,
            "argv": argv,
            "log": f"logs/{name}.log",
            "returncode": None,
        }
        rows.append(row)
        try:
            with log.open("w", encoding="utf-8") as handle:
                completed = subprocess.run(
                    argv, stdout=handle, stderr=subprocess.STDOUT, cwd=repo, check=False
                )
        except OSError as exc:
            row["status"] = ERROR
            return ERROR, f"command {name!r} could not start: {exc}"
        row["returncode"] = completed.returncode
        if completed.returncode == 0:
            row["status"] = PASS
            continue
        if completed.returncode == 3:
            row["status"] = BLOCKED
            return BLOCKED, f"command {name!r} reported a missing prerequisite (exit 3)"
        row["status"] = ERROR
        return (
            ERROR,
            f"command {name!r} exited with {completed.returncode}; see logs/{name}.log",
        )
    return None, ""


def _is_number(value: Any) -> bool:
    return value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )


def _check_metrics(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError("metrics must be a list of metric rows")  # noqa: TRY004
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("metric"), str):
            raise ValueError(f"metrics[{index}] needs a string 'metric'")  # noqa: TRY004
        if not isinstance(row.get("bin", {}), dict):
            raise ValueError(f"metrics[{index}].bin must be an object")  # noqa: TRY004
        for key in ("value", "lo", "hi"):
            if not _is_number(row.get(key)):
                raise ValueError(f"metrics[{index}].{key} must be a number or null")
    return rows


def _read_metrics(path: Path) -> tuple[str | None, str, list[dict[str, Any]]]:
    """Return (status, message, rows); status None means the metrics are usable."""
    if not path.is_file():
        return ERROR, "no metrics.json written by the case commands", []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ERROR, f"cannot read metrics.json: {exc}", []
    if isinstance(data, dict) and "blocked" in data:
        return BLOCKED, str(data["blocked"]), []
    if isinstance(data, dict) and "metrics" in data:
        data = data["metrics"]
    try:
        return None, "", _check_metrics(data)
    except ValueError as exc:
        return ERROR, f"invalid metrics.json: {exc}", []


def _record(
    specs: list[dict[str, Any]], metrics: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Report-only rows for ``record`` entries, and the problems found (no match)."""
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    for spec in specs:
        select = spec.get("select", {})
        matched = [
            m
            for m in metrics
            if m["metric"] == spec["metric"]
            and gates.select_matches(select, m.get("bin", {}))
        ]
        if not matched:
            problems.append(f"record {spec['metric']}: no metric matches")
        for m in matched:
            value = m.get("value")
            rows.append(
                {
                    "metric": m["metric"],
                    "bin": m.get("bin", {}),
                    "value": value,
                    "lo": m.get("lo", value),
                    "hi": m.get("hi", value),
                    "status": RECORDED,
                }
            )
    return rows, problems


def _execute(
    case: dict[str, Any], repo: Path, out: Path, result: dict[str, Any]
) -> tuple[str, str]:
    result["requirements"] = check_requirements(case["requires"], repo)
    missing = [r for r in result["requirements"] if not r["ok"]]
    if missing:
        return BLOCKED, "missing prerequisite(s): " + "; ".join(
            f"{r['key']} ({r['detail']})" for r in missing
        )

    status, message = _run_commands(case, repo, out, result["commands"])
    if status is not None:
        return status, message

    status, message, metrics = _read_metrics(out / "metrics.json")
    if status is not None:
        return status, message

    statuses: list[str] = []
    problems: list[str] = []
    if case["gates"]:
        evaluation = gates.evaluate(case["gates"], metrics)
        result["gates"] = evaluation["gates"]
        statuses.append(evaluation["status"])
        for entry in evaluation["gates"]:
            if entry["status"] != PASS:
                problems.append(f"{entry['metric']}: {entry['status']}")
    result["recorded"], record_problems = _record(case["record"], metrics)
    if record_problems:
        statuses.append(ERROR)
        problems.extend(record_problems)
    if not case["gates"]:
        statuses.append(RECORDED)
    return worst(statuses), "; ".join(problems)


def _jsonable(value: Any) -> Any:
    """Make a value strict JSON: non-finite floats become null, tuples and paths lists/strings."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _run_case(case: dict[str, Any], repo: Path, out_root: Path) -> dict[str, Any]:
    out = (out_root / case["id"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.json", "result.json"):
        (out / stale).unlink(missing_ok=True)

    result: dict[str, Any] = {
        "id": case["id"],
        "name": case["name"],
        "stage": case["stage"],
        "kind": case["kind"],
        "requirements": [],
        "commands": [],
        "gates": [],
        "recorded": [],
    }
    try:
        status, message = _execute(case, repo, out, result)
    except Exception as exc:  # noqa: BLE001  # a broken case must not stop the suite
        status, message = ERROR, f"{type(exc).__name__}: {exc}"
    result["status"] = status
    result["exit_code"] = EXIT_CODES[status]
    result["message"] = message
    (out / "result.json").write_text(
        json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8"
    )
    return result


def _run_cases(
    cases: list[dict[str, Any]], repo: Path, out_dir: Path, suite_id: str | None
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for case in cases:
        result = _run_case(case, repo, out_dir)
        entries.append(
            {
                "id": case["id"],
                "name": case["name"],
                "status": result["status"],
                "message": result["message"],
                "result": f"{case['id']}/result.json",
            }
        )
    overall = worst([entry["status"] for entry in entries])
    summary = {
        "suite": suite_id,
        "overall": overall,
        "exit_code": EXIT_CODES[overall],
        "cases": entries,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_case(
    case_path: str | Path, out_dir: str | Path, repo: str | Path | None = None
) -> dict[str, Any]:
    """Run one case into ``out_dir``; writes and returns the summary (one case)."""
    case = load_case(case_path)
    root = Path(repo).resolve() if repo else find_repo(case_path)
    return _run_cases([case], root, Path(out_dir).resolve(), None)


def run_suite(
    suite_path: str | Path, out_dir: str | Path, repo: str | Path | None = None
) -> dict[str, Any]:
    """Run every case of a suite into ``out_dir``; writes and returns the summary."""
    suite = load_suite(suite_path)
    root = Path(repo).resolve() if repo else find_repo(suite_path)
    return _run_cases(suite["cases"], root, Path(out_dir).resolve(), suite["id"])
