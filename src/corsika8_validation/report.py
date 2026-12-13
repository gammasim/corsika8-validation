"""Markdown report from a results directory (summary.json plus per-case result.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .gates import BLOCKED, ERROR, FAIL, INCONCLUSIVE

UNRESOLVED = (FAIL, INCONCLUSIVE, ERROR, BLOCKED)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _interval(lo: Any, hi: Any) -> str:
    if lo is None or hi is None:
        return "-"
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _bin(bin_: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in bin_.items()) if bin_ else "-"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _row(
    metric: str, bin_: str, value: Any, lo: Any, hi: Any, tolerance: str, verdict: str
) -> str:
    cells = [metric, bin_, _fmt(value), _interval(lo, hi), tolerance, verdict]
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


HEADER = [
    "| Metric | Bin | Value | Interval (95 %) | Tolerance | Verdict |",
    "|---|---|---|---|---|---|",
]


def _case_section(entry: dict[str, Any], result: dict[str, Any] | None) -> list[str]:
    lines = [f"### `{entry['id']}` {entry['name']}: {entry['status']}", ""]
    if result is None:
        lines += [f"No result file found at `{entry['result']}`.", ""]
        return lines
    if result.get("message"):
        lines += [result["message"], ""]
    if result.get("gates"):
        lines += HEADER
        for gate in result["gates"]:
            label = gate["metric"] + (f" [{gate['unit']}]" if gate.get("unit") else "")
            tol = f"{gate['kind']} {gate['tol']}"
            if gate.get("select"):
                tol += " " + _bin(gate["select"])
            if not gate["bins"]:
                lines.append(
                    _row(
                        label,
                        gate.get("message", "-"),
                        None,
                        None,
                        None,
                        tol,
                        gate["status"],
                    )
                )
            for b in gate["bins"]:
                lines.append(
                    _row(
                        label,
                        _bin(b["bin"]),
                        b["value"],
                        b["lo"],
                        b["hi"],
                        _interval(b["tlo"], b["thi"]),
                        b["status"],
                    )
                )
        lines.append("")
    if result.get("recorded"):
        lines += ["Recorded (report only):", "", HEADER[0], HEADER[1]]
        for r in result["recorded"]:
            lines.append(
                _row(
                    r["metric"],
                    _bin(r["bin"]),
                    r["value"],
                    r["lo"],
                    r["hi"],
                    "-",
                    r["status"],
                )
            )
        lines.append("")
    return lines


def render(summary: dict[str, Any], results: dict[str, dict[str, Any] | None]) -> str:
    """Render the report text. ``results`` maps case id to its result (None if missing)."""
    lines = ["# Validation report", ""]
    if summary.get("suite"):
        lines.append(f"Suite: `{summary['suite']}`")
    lines += [f"Overall: **{summary['overall']}** (exit {summary['exit_code']})", ""]

    lines += ["## Unresolved", ""]
    unresolved = [e for e in summary["cases"] if e["status"] in UNRESOLVED]
    if not unresolved:
        lines += ["None.", ""]
    for entry in unresolved:
        text = f"- `{entry['id']}` {entry['name']}: **{entry['status']}**"
        if entry.get("message"):
            text += f" ({entry['message']})"
        lines.append(text)
        result = results.get(entry["id"]) or {}
        for gate in result.get("gates", []):
            for b in gate["bins"]:
                if b["status"] in UNRESOLVED:
                    lines.append(
                        f"  - {gate['metric']} {_bin(b['bin'])}: {b['status']}, "
                        f"interval {_interval(b['lo'], b['hi'])}, tolerance {_interval(b['tlo'], b['thi'])}"
                    )
    lines.append("")

    lines += ["## Cases", "", "| Case | Stage | Status |", "|---|---|---|"]
    for entry in summary["cases"]:
        result = results.get(entry["id"]) or {}
        stage = result.get("stage", "-")
        lines.append(
            f"| `{entry['id']}` {entry['name']} | {stage} | {entry['status']} |"
        )
    lines.append("")

    for entry in summary["cases"]:
        lines += _case_section(entry, results.get(entry["id"]))
    return "\n".join(lines).rstrip() + "\n"


def write_report(results_dir: str | Path, out_file: str | Path) -> Path:
    """Read ``<results_dir>/summary.json`` and its case results; write the Markdown report."""
    root = Path(results_dir)
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"no summary.json in {root}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any] | None] = {}
    for entry in summary["cases"]:
        path = root / entry["result"]
        results[entry["id"]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        )
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(summary, results), encoding="utf-8")
    return out
