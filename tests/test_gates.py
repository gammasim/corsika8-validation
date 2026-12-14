"""Unit tests for the pure decision functions in corsika8_validation.gates."""

import numpy as np
import pytest

from corsika8_validation import gates
from corsika8_validation.gates import (
    BLOCKED,
    ERROR,
    EXIT_CODES,
    FAIL,
    INCONCLUSIVE,
    PASS,
    RECORDED,
    bootstrap_interval,
    decide,
    evaluate,
    select_matches,
    tolerance_interval,
    worst,
)

# decide ---------------------------------------------------------------------


def test_decide_inside_is_pass():
    assert decide(0.95, 1.05, 0.9, 1.1) == PASS


def test_decide_equal_intervals_is_pass():
    assert decide(0.9, 1.1, 0.9, 1.1) == PASS


def test_decide_disjoint_above_and_below_is_fail():
    assert decide(1.2, 1.3, 0.9, 1.1) == FAIL
    assert decide(0.5, 0.8, 0.9, 1.1) == FAIL


def test_decide_straddling_edge_is_inconclusive():
    assert decide(1.05, 1.2, 0.9, 1.1) == INCONCLUSIVE
    assert decide(0.8, 0.95, 0.9, 1.1) == INCONCLUSIVE


def test_decide_touching_intervals_are_not_disjoint():
    # hi == tlo shares a point: cannot decide.
    assert decide(0.5, 0.9, 0.9, 1.1) == INCONCLUSIVE
    assert decide(1.1, 1.5, 0.9, 1.1) == INCONCLUSIVE


def test_decide_interval_wider_than_tolerance_is_inconclusive():
    assert decide(0.5, 1.5, 0.9, 1.1) == INCONCLUSIVE


def test_decide_zero_width_on_tolerance_edge_is_pass():
    assert decide(1.1, 1.1, 0.9, 1.1) == PASS


def test_decide_rejects_reversed_or_nonfinite():
    with pytest.raises(ValueError):
        decide(1.0, 0.5, 0.9, 1.1)
    with pytest.raises(ValueError):
        decide(1.0, 1.0, 1.1, 0.9)
    with pytest.raises(ValueError):
        decide(float("nan"), 1.0, 0.9, 1.1)


# tolerance_interval ---------------------------------------------------------


def test_tolerance_ratio():
    lo, hi = tolerance_interval("ratio", 0.1)
    assert lo == pytest.approx(0.9)
    assert hi == pytest.approx(1.1)


def test_tolerance_difference():
    assert tolerance_interval("difference", 0.02) == pytest.approx((-0.02, 0.02))


def test_tolerance_exact_around_expected():
    assert tolerance_interval("exact", 2.0, expected=100) == pytest.approx(
        (98.0, 102.0)
    )


def test_tolerance_exact_requires_expected():
    with pytest.raises(ValueError):
        tolerance_interval("exact", 2.0)


def test_tolerance_rejects_negative_tol_and_unknown_kind():
    with pytest.raises(ValueError):
        tolerance_interval("ratio", -0.1)
    with pytest.raises(ValueError):
        tolerance_interval("chi2", 0.1)


# bootstrap_interval ---------------------------------------------------------


def _mean_ratio(c7, c8):
    return float(np.mean(c8) / np.mean(c7))


def test_bootstrap_reproducible_with_same_seed():
    rng = np.random.default_rng(1)
    c7 = rng.normal(10, 2, 200)
    c8 = rng.normal(10.5, 2, 200)
    first = bootstrap_interval(_mean_ratio, c7, c8)
    second = bootstrap_interval(_mean_ratio, c7, c8)
    assert first == second


def test_bootstrap_default_seed_differs_from_other_seed():
    rng = np.random.default_rng(2)
    c7 = rng.normal(10, 2, 50)
    c8 = rng.normal(10, 2, 50)
    assert bootstrap_interval(_mean_ratio, c7, c8) != bootstrap_interval(
        _mean_ratio, c7, c8, seed=7
    )


def test_bootstrap_interval_contains_point_estimate_and_is_ordered():
    rng = np.random.default_rng(3)
    c7 = rng.normal(10, 1, 300)
    c8 = rng.normal(11, 1, 300)
    lo, hi = bootstrap_interval(_mean_ratio, c7, c8)
    assert lo < hi
    assert lo < _mean_ratio(c7, c8) < hi


def test_bootstrap_resamples_groups_with_their_own_sizes():
    # The statistic encodes the resampled sizes: each replicate is n7 * 1000 + n8.
    stat = lambda a, b: len(a) * 1000 + len(b)
    lo, hi = bootstrap_interval(stat, np.arange(7.0), np.arange(5.0), n_boot=50)
    assert lo == hi == 7 * 1000 + 5


def test_bootstrap_resamples_whole_showers_from_list_of_arrays():
    showers_c7 = [np.array([1.0]), np.array([2.0, 2.0]), np.array([3.0, 3.0, 3.0])]
    showers_c8 = [np.array([4.0, 4.0])]
    seen = []

    def stat(a, b):
        # every resampled element must be one of the original per-shower arrays
        for shower in a:
            assert any(shower is original for original in showers_c7)
        for shower in b:
            assert any(shower is original for original in showers_c8)
        seen.append(sum(len(s) for s in a))
        return float(sum(len(s) for s in a) + sum(len(s) for s in b))

    lo, hi = bootstrap_interval(stat, showers_c7, showers_c8, n_boot=100)
    assert len(seen) == 100
    # total rows are whole-shower sums: at least one shower (1 row) and at most 3 showers (9 rows)
    assert all(3 <= s <= 9 for s in seen)
    assert 3 <= lo <= hi <= 9 + 2


def test_bootstrap_rejects_empty_group_and_bad_level():
    with pytest.raises(ValueError):
        bootstrap_interval(_mean_ratio, np.array([]), np.array([1.0]))
    with pytest.raises(ValueError):
        bootstrap_interval(_mean_ratio, np.array([1.0]), np.array([1.0]), level=1.0)


# select_matches -------------------------------------------------------------


def test_select_r_max_matches_bins_ending_at_or_below_limit():
    select = {"r_max_m": 300}
    assert select_matches(select, {"r_lo_m": 175, "r_hi_m": 250})
    assert select_matches(select, {"r_lo_m": 250, "r_hi_m": 300})
    assert not select_matches(select, {"r_lo_m": 250, "r_hi_m": 350})


def test_select_r_min_matches_bins_starting_at_or_above_limit():
    select = {"r_min_m": 300}
    assert select_matches(select, {"r_lo_m": 300, "r_hi_m": 350})
    assert select_matches(select, {"r_lo_m": 350, "r_hi_m": 400})
    assert not select_matches(select, {"r_lo_m": 250, "r_hi_m": 300})


def test_select_equality_keys_and_combination():
    assert select_matches({"azimuth_bin": 0}, {"azimuth_bin": 0, "r_hi_m": 75})
    assert not select_matches({"azimuth_bin": 0}, {"azimuth_bin": 1})
    assert not select_matches({"azimuth_bin": 0}, {"r_hi_m": 75})
    combined = {"r_min_m": 75, "r_max_m": 250}
    assert select_matches(combined, {"r_lo_m": 75, "r_hi_m": 125})
    assert not select_matches(combined, {"r_lo_m": 50, "r_hi_m": 125})


def test_select_empty_matches_everything():
    assert select_matches({}, {"anything": 1})


# worst / evaluate -------------------------------------------------------------


def test_worst_order():
    assert worst([PASS, INCONCLUSIVE]) == INCONCLUSIVE
    assert worst([INCONCLUSIVE, BLOCKED]) == BLOCKED
    assert worst([BLOCKED, ERROR]) == ERROR
    assert worst([ERROR, FAIL, PASS]) == FAIL
    assert worst([PASS, RECORDED]) == PASS
    assert worst([RECORDED, RECORDED]) == RECORDED


def test_exit_codes_match_design():
    assert EXIT_CODES == {
        "PASS": 0,
        "FAIL": 1,
        "ERROR": 2,
        "BLOCKED": 3,
        "INCONCLUSIVE": 4,
        "RECORDED": 0,
    }


def _metric(value, lo=None, hi=None, **bin_):
    row = {
        "metric": "ratio_density",
        "bin": {"r_lo_m": 0, "r_hi_m": 75, **bin_},
        "value": value,
    }
    if lo is not None:
        row["lo"] = lo
        row["hi"] = hi
    return row


def test_evaluate_pass_and_select_per_bin():
    metrics = [
        _metric(1.0, 0.97, 1.03, r_lo_m=0, r_hi_m=75),
        _metric(1.0, 0.97, 1.03, r_lo_m=75, r_hi_m=125),
        _metric(1.3, 1.25, 1.35, r_lo_m=300, r_hi_m=350),
    ]
    gate = {
        "metric": "ratio_density",
        "kind": "ratio",
        "tol": 0.1,
        "select": {"r_max_m": 300},
    }
    result = evaluate([gate], metrics)
    assert result["status"] == PASS
    bins = result["gates"][0]["bins"]
    assert len(bins) == 2


def test_evaluate_fail_dominates_inconclusive():
    metrics = [
        _metric(1.0, 0.97, 1.03, r_lo_m=0, r_hi_m=75),
        _metric(1.2, 1.15, 1.25, r_lo_m=75, r_hi_m=125),
        _metric(1.05, 1.0, 1.2, r_lo_m=125, r_hi_m=175),
    ]
    gates_list = [{"metric": "ratio_density", "kind": "ratio", "tol": 0.1}]
    assert evaluate(gates_list, metrics)["status"] == FAIL
    only_inconclusive = [metrics[0], metrics[2]]
    assert evaluate(gates_list, only_inconclusive)["status"] == INCONCLUSIVE


def test_evaluate_unmatched_gate_is_error():
    metrics = [_metric(1.0, 0.99, 1.01, r_lo_m=0, r_hi_m=75)]
    gate = {"metric": "other", "kind": "ratio", "tol": 0.1}
    result = evaluate([gate], metrics)
    assert result["status"] == ERROR
    assert result["gates"][0]["status"] == ERROR


def test_evaluate_select_without_match_is_error():
    metrics = [_metric(1.0, 0.99, 1.01, r_lo_m=0, r_hi_m=75)]
    gate = {
        "metric": "ratio_density",
        "kind": "ratio",
        "tol": 0.1,
        "select": {"r_min_m": 500},
    }
    assert evaluate([gate], metrics)["status"] == ERROR


def test_evaluate_defaults_interval_to_value_for_deterministic_check():
    metrics = [{"metric": "sin2", "bin": {}, "value": 1e-7}]
    gate = {"metric": "sin2", "kind": "difference", "tol": 1e-6}
    result = evaluate([gate], metrics)
    assert result["status"] == PASS


def test_evaluate_exact_gate_uses_expected():
    metrics = [{"metric": "count", "bin": {}, "value": 100, "lo": 100, "hi": 100}]
    gate = {"metric": "count", "kind": "exact", "tol": 0, "expected": 100}
    assert evaluate([gate], metrics)["status"] == PASS
    gate_off = {"metric": "count", "kind": "exact", "tol": 0, "expected": 101}
    assert evaluate([gate_off], metrics)["status"] == FAIL


def test_evaluate_nonfinite_value_is_error_for_that_bin():
    metrics = [{"metric": "m", "bin": {}, "value": float("nan")}]
    gate = {"metric": "m", "kind": "difference", "tol": 0.1}
    assert evaluate([gate], metrics)["status"] == ERROR


def test_evaluate_no_gates_is_recorded():
    assert evaluate([], [])["status"] == RECORDED


def test_module_exports_bootstrap_default():
    assert gates.DEFAULT_BOOTSTRAP == 2000


def test_underpowered_row_is_inconclusive():
    from corsika8_validation import gates

    gate = [{"metric": "m", "kind": "ratio", "tol": 0.02}]
    rows = [
        {
            "metric": "m",
            "bin": {},
            "value": 1.0,
            "lo": None,
            "hi": None,
            "underpowered": True,
        }
    ]
    assert gates.evaluate(gate, rows)["status"] == gates.INCONCLUSIVE
