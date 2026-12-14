"""Site fixed-depth starts: C8 injection and C7 start heights from the atmosphere (synthetic tables).

Also: legacy card and argv outputs are byte-identical to the recorded golden hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from corsika8_validation import cards
from corsika8_validation import site_inputs as si

REPO = Path(__file__).resolve().parents[1]
C_M_PER_NS = 0.299792458
TOP_M = 120_000.0


# rho = C h_km^-2: depth 135.794 g/cm2 falls at about 15 km (test profile, not a physical atmosphere)
C_TEST = 0.0233


def _power_law_table(path: Path, k: float = 2.0) -> Path:
    """Density rho = C h_km^-k g/cm3 at 1 km nodes, thickness = exact depth above each node."""
    rows = ["# synthetic power-law profile", "altitude density thickness"]
    for h in range(1, 121):
        rho = C_TEST * h ** (-k)
        thick = _power_law_depth(h * 1000.0, k)
        rows.append(f"{float(h):.6f} {rho:.9e} {thick:.9e}")
    path.write_text("\n".join(rows) + "\n")
    return path


def _power_law_depth(h_m: float, k: float = 2.0) -> float:
    """Depth above h [g/cm2] of rho = C_TEST (h_km)^-k g/cm3, integrated to 120 km (C8 convention)."""
    c = C_TEST  # rho at 1 km
    h_km, top_km = h_m / 1000.0, 120.0
    # integral of c h^-k dh (h in km) -> g/cm2 with dh in cm: dh_km * 1e5 cm
    return 1e5 * c * (h_km ** (1 - k) - top_km ** (1 - k)) / (k - 1)


def _exp_table(path: Path, scale_m: float = 8500.0, t0: float = 1000.0) -> Path:
    """Thickness T = t0 exp(-h/H) (g/cm2) at 1 km nodes, density column = -dT/dh / (100 scale)."""
    rows = ["altitude density thickness"]
    for h in range(121):
        h_m = 1000.0 * h
        thick = t0 * math.exp(-h_m / scale_m)
        rho = thick / (scale_m * 100.0) if h < 120 else 0.0
        rows.append(f"{h:.1f} {rho:.9e} {thick:.9e}")
    path.write_text("\n".join(rows) + "\n")
    return path


def test_c7_start_height_recovers_exponential_thickness(tmp_path):
    path = _exp_table(tmp_path / "exp.dat")
    alt, _, thick = si.read_profile_table(path)
    h_true = 14_700.0
    depth = 1000.0 * math.exp(-h_true / 8500.0)
    assert si.c7_start_height_m(depth, alt, thick) == pytest.approx(h_true, abs=1e-3)


def test_c8_injection_height_recovers_power_law_depth(tmp_path):
    path = _power_law_table(tmp_path / "pl.dat")
    alt, rho, _ = si.read_profile_table(path)
    h_true = 14_850.0
    depth = _power_law_depth(h_true)
    assert si.c8_injection_height_m(depth, alt, rho) == pytest.approx(h_true, abs=0.05)


def test_c8_and_c7_heights_differ_when_thickness_column_is_not_the_integral(tmp_path):
    # a table whose thickness column is 2 % above the integral of rho: the two heights differ
    path = tmp_path / "mixed.dat"
    rows = ["altitude density thickness"]
    for h in range(1, 121):
        rho = C_TEST * h ** (-2.0)
        rows.append(f"{h:.1f} {rho:.9e} {1.02 * _power_law_depth(h * 1000.0):.9e}")
    path.write_text("\n".join(rows) + "\n")
    alt, rho, thick = si.read_profile_table(path)
    depth = 135.794
    h_c7 = si.c7_start_height_m(depth, alt, thick)
    h_c8 = si.c8_injection_height_m(depth, alt, rho)
    assert h_c7 != pytest.approx(h_c8, abs=1.0)


def test_read_profile_table_accepts_positional_and_named_columns(tmp_path):
    named = tmp_path / "named.ecsv"
    named.write_text(
        "# meta\naltitude density thickness refractive_index\n1.0 2e-3 3e2 1e-4\n2.0 1e-3 1e2 1e-4\n"
    )
    plain = tmp_path / "plain.dat"
    plain.write_text("# comment\n1.0 2e-3 3e2 1e-4\n2.0 1e-3 1e2 1e-4\n")
    a1 = si.read_profile_table(named)
    a2 = si.read_profile_table(plain)
    for x, y in zip(a1, a2):
        assert list(x) == list(y)
    assert list(a1[2]) == [300.0, 100.0]


def test_depth_outside_table_is_refused(tmp_path):
    path = _exp_table(tmp_path / "exp.dat")
    alt, rho, thick = si.read_profile_table(path)
    with pytest.raises(si.SiteInputError):
        si.c7_start_height_m(1e6, alt, thick)
    with pytest.raises(si.SiteInputError):
        si.c8_injection_height_m(1e6, alt, rho)


def _site_case(path_case: Path, table: Path) -> tuple[dict, dict]:
    case = json.loads((REPO / "cases/shower/north-z20-mu100-fixed.json").read_text())
    resolved = {
        "atmosphere": {"path": str(table)},
        "observation_level_m": {"value": 2156.0},
    }
    return case, resolved


def test_site_fixed_depth_uses_atmosphere_heights_in_cards(tmp_path):
    table = _power_law_table(tmp_path / "pl.dat")
    alt, rho, thick = si.read_profile_table(table)
    case, resolved = _site_case(tmp_path, table)
    depth = float(case["start"]["depth_gcm2"])
    h_c8 = si.c8_injection_height_m(depth, alt, rho)
    h_c7 = si.c7_start_height_m(depth, alt, thick)
    b8 = cards.build_block(case, "c8", 0, resolved=resolved)
    b7 = cards.build_block(case, "c7", 0, resolved=resolved)
    inj = float(b8.argv[b8.argv.index("--injection-height") + 1])
    assert inj == pytest.approx(h_c8, rel=1e-8)
    assert b7.c7_start_height_m == pytest.approx(h_c7)
    assert b8.c8_injection_height_m == pytest.approx(h_c8)
    expected_shift = (
        (TOP_M - h_c7) / math.cos(math.radians(case["zenith_deg"])) / C_M_PER_NS
    )
    assert b7.time_shift_ns == pytest.approx(expected_shift, rel=1e-12)
    assert "FIXCHI 135.794" in b7.card


def test_site_fixed_depth_rejects_explicit_height(tmp_path):
    table = _power_law_table(tmp_path / "pl.dat")
    case, resolved = _site_case(tmp_path, table)
    case["start"]["height_m"] = 15001.15
    with pytest.raises(cards.ConfigError):
        cards.build_block(case, "c8", 0, resolved=resolved)


def test_legacy_blocks_are_byte_identical_to_golden_hashes():
    golden = json.loads((REPO / "fixtures/golden/legacy-blocks.json").read_text())[
        "entries"
    ]
    checked = 0
    for key, digest in golden.items():
        rel, code = key.split("|")
        case = json.loads((REPO / rel).read_text())
        b = cards.build_block(case, code, 0)
        entry = {"card": b.card, "argv": b.argv, "time_shift_ns": b.time_shift_ns}
        assert (
            hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            == digest
        ), key
        checked += 1
    assert checked == len(golden) == 188
