"""Compare two emission tables segment by segment and sub-step by sub-step.

Matching: bunches are matched on (event_id, track_id, segment, substep). A metric value of
None means it could not be computed (no matched bunch, or zero reference yield).
Metrics (lo = hi = value, bin = {}):
  substep_count_mismatches        segments whose sub-step count (MSTEPC) differs
  bunch_count_mismatches          segments whose bunch count or set of sub-steps differs
  yield_rel_diff_total            |sum B - sum A| / sum A over all segments (gated, plan: 1 %)
  yield_rel_diff_max              max over segments of |sum B - sum A| / sum A (near-threshold
                                  segments with tiny yields dominate it; report only)
  cos_cone_absdiff_max            max |cos_cone A - cos_cone B| over matched bunches
  time_absdiff_max_ns             max |t A - t B| (ns) over matched bunches
  sin2_absdiff_max_near_threshold max |sin^2 A - sin^2 B| over matched bunches with
                                  (sin^2 A + sin^2 B)/2 < near_threshold_sin2
Sub-step counts come from the sidecar `segments` list. Without it, the largest sub-step
index seen in the rows is used and the fallback is counted in the summary.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .segments import Bunch, EmissionTable, read_emission_table

DEFAULT_NEAR_THRESHOLD_SIN2 = 0.01
Key = tuple[int, int, int]


@dataclass
class ComparisonSummary:
    segments_a: int
    segments_b: int
    segments_compared: int
    bunches_a: int
    bunches_b: int
    matched_bunches: int
    yield_undefined_segments: int
    substep_fallback_segments: int
    near_threshold_bunches: int

    def __str__(self) -> str:
        return (
            f"segments A {self.segments_a} B {self.segments_b} compared {self.segments_compared}; "
            f"bunches A {self.bunches_a} B {self.bunches_b} matched {self.matched_bunches} "
            f"(near threshold {self.near_threshold_bunches}); yield undefined "
            f"{self.yield_undefined_segments}; sub-step fallback {self.substep_fallback_segments}"
        )


def _group(bunches: list[Bunch]) -> dict[Key, dict[int, Bunch]]:
    grouped: dict[Key, dict[int, Bunch]] = {}
    for b in bunches:
        grouped.setdefault(b.key, {})[b.substep] = b
    return grouped


def _entry(value: float | None) -> dict[str, Any]:
    return {"metric": "", "bin": {}, "value": value, "lo": value, "hi": value}


def compare_tables(
    a: EmissionTable,
    b: EmissionTable,
    *,
    near_threshold_sin2: float = DEFAULT_NEAR_THRESHOLD_SIN2,
) -> tuple[list[dict[str, Any]], ComparisonSummary]:
    ga = _group(a.bunches)
    gb = _group(b.bunches)
    keys = sorted(set(ga) | set(gb) | set(a.segment_info) | set(b.segment_info))
    fallback = 0
    yield_undefined = 0

    def substeps(key: Key, table: EmissionTable, bunch_map: dict[int, Bunch]) -> int:
        nonlocal fallback
        info = table.segment_info.get(key)
        if info is not None and "substeps" in info:
            return int(info["substeps"])
        fallback += 1
        return max(bunch_map, default=0)

    substep_mismatch = 0
    bunch_mismatch = 0
    yield_max: float | None = None
    cos_max: float | None = None
    time_max: float | None = None
    sin2_max: float | None = None
    matched = 0
    near = 0
    compared = 0
    total_a = 0.0
    total_b = 0.0

    for key in keys:
        ba = ga.get(key, {})
        bb = gb.get(key, {})
        if substeps(key, a, ba) != substeps(key, b, bb):
            substep_mismatch += 1
        if set(ba) != set(bb):
            bunch_mismatch += 1
        if not ba and not bb:
            continue
        compared += 1

        sum_a = sum(x.photons for x in ba.values())
        sum_b = sum(x.photons for x in bb.values())
        total_a += sum_a
        total_b += sum_b
        if sum_a > 0:
            rel = abs(sum_b - sum_a) / sum_a
            yield_max = rel if yield_max is None else max(yield_max, rel)
        elif sum_b > 0:
            yield_undefined += 1
        # both zero: nothing to compare

        for sub in set(ba) & set(bb):
            x, y = ba[sub], bb[sub]
            matched += 1
            cos_diff = abs(x.cos_cone - y.cos_cone)
            cos_max = cos_diff if cos_max is None else max(cos_max, cos_diff)
            time_diff = abs(x.t - y.t)
            time_max = time_diff if time_max is None else max(time_max, time_diff)
            sin2_a = (1.0 - x.cos_cone) * (1.0 + x.cos_cone)
            sin2_b = (1.0 - y.cos_cone) * (1.0 + y.cos_cone)
            if 0.5 * (sin2_a + sin2_b) < near_threshold_sin2:
                near += 1
                diff = abs(sin2_a - sin2_b)
                sin2_max = diff if sin2_max is None else max(sin2_max, diff)

    if yield_undefined:
        yield_max = (
            None  # a relative difference against a zero reference is not defined
        )

    metrics_values = [
        ("substep_count_mismatches", substep_mismatch),
        ("bunch_count_mismatches", bunch_mismatch),
        (
            "yield_rel_diff_total",
            abs(total_b - total_a) / total_a if total_a > 0 else None,
        ),
        ("yield_rel_diff_max", yield_max),
        ("cos_cone_absdiff_max", cos_max),
        ("time_absdiff_max_ns", time_max),
        ("sin2_absdiff_max_near_threshold", sin2_max),
    ]
    metrics = []
    for name, value in metrics_values:
        if value is not None and not math.isfinite(value):
            value = None
        entry = _entry(value)
        entry["metric"] = name
        metrics.append(entry)

    summary = ComparisonSummary(
        segments_a=len({k for k in ga} | set(a.segment_info)),
        segments_b=len({k for k in gb} | set(b.segment_info)),
        segments_compared=compared,
        bunches_a=len(a.bunches),
        bunches_b=len(b.bunches),
        matched_bunches=matched,
        yield_undefined_segments=yield_undefined,
        substep_fallback_segments=fallback,
        near_threshold_bunches=near,
    )
    return metrics, summary


def compare_files(
    a_csv: str | Path,
    b_csv: str | Path,
    out_json: str | Path,
    *,
    near_threshold_sin2: float = DEFAULT_NEAR_THRESHOLD_SIN2,
) -> tuple[list[dict[str, Any]], ComparisonSummary]:
    a = read_emission_table(a_csv)
    b = read_emission_table(b_csv)
    metrics, summary = compare_tables(a, b, near_threshold_sin2=near_threshold_sin2)
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    return metrics, summary
