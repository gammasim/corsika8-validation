"""Pure decision functions for the validation harness (see docs/design.md).

Status values, the worst-status ordering, the decision rule, tolerance intervals,
the shower bootstrap and evaluation of gates against metric rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

PASS = "PASS"
FAIL = "FAIL"
ERROR = "ERROR"
BLOCKED = "BLOCKED"
INCONCLUSIVE = "INCONCLUSIVE"
RECORDED = "RECORDED"

EXIT_CODES = {PASS: 0, FAIL: 1, ERROR: 2, BLOCKED: 3, INCONCLUSIVE: 4, RECORDED: 0}
# Higher rank is worse. PASS ranks above RECORDED so that a mix reports PASS.
_RANK = {RECORDED: 0, PASS: 1, INCONCLUSIVE: 2, BLOCKED: 3, ERROR: 4, FAIL: 5}

DEFAULT_SEED = 20261213
DEFAULT_BOOTSTRAP = 2000


def worst(statuses: Sequence[str]) -> str:
    """Worst status in the order FAIL > ERROR > BLOCKED > INCONCLUSIVE > PASS > RECORDED."""
    if not statuses:
        return RECORDED
    for status in statuses:
        if status not in _RANK:
            raise ValueError(f"unknown status {status!r}")
    return max(statuses, key=lambda status: _RANK[status])


def decide(lo: float, hi: float, tlo: float, thi: float) -> str:
    """PASS if [lo, hi] lies inside [tlo, thi]; FAIL if disjoint; else INCONCLUSIVE.

    Touching intervals (``hi == tlo``) share a point and are not disjoint.
    """
    for name, value in (("lo", lo), ("hi", hi), ("tlo", tlo), ("thi", thi)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
    if lo > hi:
        raise ValueError(f"interval [{lo}, {hi}] is reversed")
    if tlo > thi:
        raise ValueError(f"tolerance [{tlo}, {thi}] is reversed")
    if tlo <= lo and hi <= thi:
        return PASS
    if hi < tlo or lo > thi:
        return FAIL
    return INCONCLUSIVE


def tolerance_interval(
    kind: str, tol: float, expected: float | None = None
) -> tuple[float, float]:
    """Tolerance interval: ratio ``1 ± tol``, difference ``± tol``, exact ``expected ± tol``."""
    if not math.isfinite(tol) or tol < 0:
        raise ValueError(f"tol must be a finite number >= 0, got {tol!r}")
    if kind == "ratio":
        return 1.0 - tol, 1.0 + tol
    if kind == "difference":
        return -tol, tol
    if kind == "exact":
        if expected is None or not math.isfinite(expected):
            raise ValueError("exact gates need a finite expected value")
        return expected - tol, expected + tol
    raise ValueError(f"unknown gate kind {kind!r}")


def _count(samples: Any) -> int:
    return len(samples)


def _take(samples: Any, index: np.ndarray) -> Any:
    if isinstance(samples, np.ndarray):
        return samples[index]
    return [samples[i] for i in index]


def bootstrap_interval(
    stat_fn: Callable[[Any, Any], float],
    samples_c7: Any,
    samples_c8: Any,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of ``stat_fn(c7, c8)``.

    Each sample is one shower: a 1-D array of per-shower values, or a sequence of
    per-shower arrays (whole showers, with all their reuses and telescopes, are
    resampled). C7 and C8 are resampled independently with the same seeded generator.
    Non-finite replicates are dropped; at least 90 % must remain.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot!r}")
    n7, n8 = _count(samples_c7), _count(samples_c8)
    if n7 == 0 or n8 == 0:
        raise ValueError("bootstrap needs at least one shower in each group")

    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        index7 = rng.integers(0, n7, n7)
        index8 = rng.integers(0, n8, n8)
        stats[b] = float(stat_fn(_take(samples_c7, index7), _take(samples_c8, index8)))
    finite = stats[np.isfinite(stats)]
    if finite.size < 0.9 * n_boot:
        raise ValueError(
            f"only {finite.size} of {n_boot} bootstrap statistics are finite"
        )
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def select_matches(select: dict[str, Any], bin_: dict[str, Any]) -> bool:
    """Whether a bin is selected by a gate's ``select``.

    ``r_max_m: X`` matches bins with ``r_hi_m <= X``; ``r_min_m: X`` bins with
    ``r_lo_m >= X`` (bins without radial bounds never match these); any other key must equal
    the bin's value. All keys must match.
    """
    for key, wanted in select.items():
        if key == "r_max_m":
            if bin_.get("r_hi_m") is None or not bin_["r_hi_m"] <= wanted:
                return False
        elif key == "r_min_m":
            if bin_.get("r_lo_m") is None or not bin_["r_lo_m"] >= wanted:
                return False
        elif key not in bin_ or bin_[key] != wanted:
            return False
    return True


def _finite_or_none(value: Any) -> bool:
    return value is not None and math.isfinite(value)


def evaluate(
    gates: Sequence[dict[str, Any]], metrics: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate gates against metric rows ``{"metric", "bin", "value", "lo", "hi"}``.

    ``lo``/``hi`` default to ``value`` (deterministic check). A gate that matches no
    metric, or a bin with a non-finite value, gives ERROR. Returns the overall status
    and per-gate results with one entry per matched bin.
    """
    results: list[dict[str, Any]] = []
    for gate in gates:
        select = gate.get("select", {})
        kind = gate["kind"]
        entry: dict[str, Any] = {
            "metric": gate["metric"],
            "kind": kind,
            "tol": gate["tol"],
            "select": select,
            "unit": gate.get("unit", ""),
            "bins": [],
        }
        rows = [
            row
            for row in metrics
            if row["metric"] == gate["metric"]
            and select_matches(select, row.get("bin", {}))
        ]
        if not rows:
            entry["status"] = ERROR
            entry["message"] = "no metric matches this gate"
            results.append(entry)
            continue

        tlo, thi = tolerance_interval(kind, gate["tol"], gate.get("expected"))
        for row in rows:
            value = row.get("value")
            lo = row.get("lo", value)
            hi = row.get("hi", value)
            bin_result: dict[str, Any] = {
                "metric": row["metric"],
                "bin": row.get("bin", {}),
                "value": value,
                "lo": lo,
                "hi": hi,
                "tlo": tlo,
                "thi": thi,
            }
            if row.get("underpowered") and _finite_or_none(value):
                # too little light for an interval: collect more showers
                bin_result["status"] = INCONCLUSIVE
            elif _finite_or_none(value) and _finite_or_none(lo) and _finite_or_none(hi):
                bin_result["status"] = decide(lo, hi, tlo, thi)
            else:
                bin_result["status"] = ERROR
            entry["bins"].append(bin_result)
        entry["status"] = worst([b["status"] for b in entry["bins"]])
        results.append(entry)

    status = worst([entry["status"] for entry in results]) if results else RECORDED
    return {"status": status, "gates": results}
