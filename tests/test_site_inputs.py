"""Tests of the stage 3 site-input resolver (corsika8_validation.site_inputs)."""

import itertools
import json
from pathlib import Path

import pytest

from corsika8_validation import site_inputs as si

MODELS = Path(si.default_models_dir())


def _models_available():
    try:
        si._model_root(MODELS)
    except si.SiteInputError:
        return False
    return True


requires_models = pytest.mark.skipif(
    not _models_available(), reason=f"simulation-models checkout not found at {MODELS}"
)


@pytest.fixture(scope="module")
def north():
    if not _models_available():
        pytest.skip("simulation-models checkout not found")
    return si.resolve("North", "8.0.0", None)


@pytest.fixture(scope="module")
def south():
    if not _models_available():
        pytest.skip("simulation-models checkout not found")
    return si.resolve("South", "8.0.0", None)


# ---------------------------------------------------------------- pure conversions


def test_fit5_depth_anchor_round_trip():
    # 5-layer fit: 135.794 g/cm2 is reached at 15.000 km (the level-2 FIXCHI value)
    assert si.fit5_thickness_gcm2(15000.0) == pytest.approx(135.794, abs=1e-3)
    assert si.fit5_height_m(135.794) == pytest.approx(15000.0, abs=0.5)


def test_fit5_is_monotonic_and_bounded():
    heights = [0.0, 1000.0, 5000.0, 10000.0, 15000.0, 25000.0, 60000.0]
    values = [si.fit5_thickness_gcm2(h) for h in heights]
    assert all(a > b for a, b in itertools.pairwise(values))
    assert si.fit5_thickness_gcm2(120000.0) == 0.0
    with pytest.raises(si.SiteInputError):
        si.fit5_height_m(0.0)


def test_fixchi_time_shift_matches_level2_value():
    # level-2 muon runs: C7_TSHIFT_NS=372715.99 for 15001.15 m at 20 deg
    assert si.c7_fixchi_time_shift_ns(15001.15, 20.0) == pytest.approx(
        372715.99, abs=0.01
    )


def test_table_height_interpolation_nodes_and_range():
    alt = [0.0, 1.0, 2.0]
    thick = [1000.0, 500.0, 100.0]
    assert si.table_height_m(500.0, alt, thick) == pytest.approx(1000.0)
    assert si.table_height_m(750.0, alt, thick) == pytest.approx(500.0)
    with pytest.raises(si.SiteInputError):
        si.table_height_m(1001.0, alt, thick)


def test_azimuth_conversion_and_alignment():
    assert si.c7_phi_deg(0.0) == pytest.approx(180.0)
    assert si.c7_phi_deg(90.0) == pytest.approx(90.0)
    assert si.c7_phi_deg(90.0, -4.3167) == pytest.approx(85.6833)
    assert si.c7_phi_deg(180.0, 10.0) == pytest.approx(10.0)


def test_field_sign_convention_pure():
    # C7 BZ is positive downwards; C8 uses z up
    assert si.c8_bz_up_ut(23.409) == pytest.approx(-23.409)
    assert si.c8_bz_up_ut(-9.367) == pytest.approx(9.367)


def test_starting_grammage_selection_like_simtools():
    entries = [
        {"instrument": "LSTN-design", "primary_particle": "muon-", "value": 580.0},
        {"instrument": "LSTN-design", "primary_particle": "default", "value": 0.0},
        {"instrument": "MSTx-NectarCam", "primary_particle": "muon-", "value": 683.0},
        {"instrument": "MSTx-NectarCam", "primary_particle": "default", "value": 0.0},
    ]
    assert si.starting_grammage_gcm2(entries, "muon-", ["LSTN-design"]) == 580.0
    assert si.starting_grammage_gcm2(entries, "muon-", ["MSTx-NectarCam"]) == 683.0
    assert si.starting_grammage_gcm2(entries, "gamma", ["LSTN-design"]) == 0.0
    assert si.starting_grammage_gcm2(entries, "muon-", ["SSTS-design"]) == 0.0


def test_sphere_height_check():
    tels = [
        {"element": "ok", "z_m": 45.0, "sphere_radius_m": 12.5},
        {"element": "low", "z_m": 3.0, "sphere_radius_m": 12.5},
    ]
    assert si.sphere_height_violations(tels) == ["low"]


# ---------------------------------------------------------------- match and overrides


def _synthetic_resolved(ecut_gamma=0.02):
    entry = si._entry
    return {
        "magnetic_field": {
            "bx_north_ut": entry(30.909, "uT", "x"),
            "bz_down_ut": entry(23.409, "uT", "y"),
        },
        "arrang_deg": entry(-4.3167, "deg", "z"),
        "observation_level_m": entry(2156.0, "m", "o"),
        "atmosphere": {"c7_file": "atm.dat", "source": "a", "sha256": "0"},
        "telescopes": [
            {
                "element": "LSTN-01",
                "x_m": -70.91,
                "y_m": -52.35,
                "z_m": 45.0,
                "sphere_radius_m": 12.5,
                "source": {"position": "p", "sphere_radius": "r"},
            },
        ],
        "ecuts_gev": entry([0.3, 0.1, 0.02, ecut_gamma], "GeV", "e"),
        "cwavlg_nm": entry([240.0, 1000.0], "nm", "w"),
        "cersiz": entry(5.0, None, "b"),
        "max_bunches": entry(1000000, None, "m"),
    }


def test_match_field_and_arrang_and_blocks_on_unmatched():
    matched = si.match(_synthetic_resolved(ecut_gamma=0.05))
    items = matched["items"]
    assert items["magnet"]["status"] == si.STATUS_MATCHED
    assert items["magnet"]["c8"] == ["--magnetic-field", "30.909", "23.409"]
    assert items["magnet"]["c7"] == "MAGNET 30.909 23.409"
    assert items["arrang"]["c8"] == ["--arrang", "-4.3167"]
    assert items["obslev"]["c8"] == ["--observation-level", "2156"]
    assert items["cwavlg"]["c8"] == ["--cher-wlmin", "240", "--cher-wlmax", "1000"]
    reasons = si.blocked_reasons(matched)
    assert reasons and all(r.startswith("ecuts") for r in reasons)
    assert si.blocked_metrics(reasons)["blocked"].startswith("ecuts")
    assert si.blocked_metrics([]) == {}
    assert si.blocked_reasons(si.match(_synthetic_resolved())) == []


def test_ecuts_gamma_electron_mismatch_is_unmatched():
    items = si.match(_synthetic_resolved(ecut_gamma=0.05))["items"]
    assert items["ecuts"]["status"] == si.STATUS_UNMATCHED
    assert items["ecuts"]["c8"] is None


def test_overrides_turn_items_into_overridden_and_unblock():
    overrides = {
        "c8": {
            "magnet": ["--magnet-diagnostic", "30.909", "23.409"],
            "arrang": ["--arrang-diagnostic", "0"],
            "max_deflection_angle": 0.001,
        },
        "c7": {"ecuts": [0.3, 0.1, 1.0, 1.0]},
    }
    matched = si.match(_synthetic_resolved(), overrides=overrides)
    assert matched["items"]["magnet"]["status"] == si.STATUS_OVERRIDDEN
    assert matched["items"]["magnet"]["c8"] == [
        "--magnet-diagnostic",
        "30.909",
        "23.409",
    ]
    assert matched["items"]["ecuts"]["status"] == si.STATUS_OVERRIDDEN
    assert matched["items"]["ecuts"]["c7"] == [0.3, 0.1, 1.0, 1.0]
    assert matched["overrides_unused"] == ["max_deflection_angle"]
    assert si.blocked_reasons(matched) == []


def test_run_items_viewcone_and_cscat():
    run = {
        "viewcone_deg": [0.0, 0.0],
        "core_scatter": [10, 150.0],
        "energy_range_gev": [100.0, 100.0],
    }
    items = si.match(_synthetic_resolved(), run=run)["items"]
    assert items["viewcone"]["status"] == si.STATUS_MATCHED
    assert items["cscat"]["c8"][:2] == ["--cher-scatter-n", "10"]
    assert items["erange"]["c7"] == "ERANGE 100 100"
    run_cone = {"viewcone_deg": [0.0, 5.0]}
    blocked = si.blocked_reasons(si.match(_synthetic_resolved(), run=run_cone))
    assert any(r.startswith("viewcone") for r in blocked)


def test_run_items_hadronic_and_phip():
    run = {
        "hadronic_model": "EPOS-LHC-R",
        "transition_gev": 79.4328,
        "azimuth_deg": 0.0,
    }
    items = si.match(_synthetic_resolved(), run=run)["items"]
    assert items["hadronic"]["c8"] == ["-M", "EPOS-LHC-R", "-T", "79.4328"]
    # C8 --azimuth takes PHIP (magnetic frame) like C7; --arrang converts it
    assert items["phip"]["status"] == si.STATUS_MATCHED
    assert items["phip"]["c8"][0] == "--azimuth"


def test_sphere_below_radius_is_unmatched():
    resolved = _synthetic_resolved()
    resolved["telescopes"][0]["z_m"] = 5.0
    assert si.match(resolved)["items"]["telescopes"]["status"] == si.STATUS_UNMATCHED


# ---------------------------------------------------------------- real model checkout


@requires_models
def test_field_signs_north_and_south(north, south):
    bz_n = north["magnetic_field"]["bz_down_ut"]["value"]
    bz_s = south["magnetic_field"]["bz_down_ut"]["value"]
    # Northern hemisphere: field points down (BZ > 0 in the C7 convention); South: up
    assert bz_n > 0 and bz_s < 0
    assert north["magnetic_field"]["bz_up_ut"]["value"] == pytest.approx(-bz_n)
    assert south["magnetic_field"]["bz_up_ut"]["value"] == pytest.approx(-bz_s)
    for site in (north, south):
        bx = site["magnetic_field"]["bx_north_ut"]["value"]
        total = (bx**2 + site["magnetic_field"]["bz_down_ut"]["value"] ** 2) ** 0.5
        assert 20.0 < total < 60.0


@requires_models
def test_north_values(north):
    assert north["magnetic_field"]["bx_north_ut"]["value"] == pytest.approx(30.909)
    assert north["arrang_deg"]["value"] == pytest.approx(-4.3167)
    assert north["observation_level_m"]["value"] == pytest.approx(2156.0)
    assert north["atmosphere"]["c7_file"] == "atmospheric_profile-1.0.0.dat"
    assert north["layout"]["name"] == "LSTN-01"
    assert north["layout"]["default"] is True
    tel = north["telescopes"][0]
    assert (tel["x_m"], tel["y_m"], tel["z_m"]) == pytest.approx((-70.91, -52.35, 45.0))
    assert tel["sphere_radius_m"] == pytest.approx(12.5)
    assert north["ecuts_gev"]["value"] == [0.3, 0.1, 0.02, 0.02]
    assert north["cwavlg_nm"]["value"] == [240.0, 1000.0]
    assert north["cersiz"]["value"] == pytest.approx(5.0)
    assert north["max_bunches"]["value"] == 1000000
    assert north["energy_limits_gev"]["value"] is None
    assert len(north["models_commit"]) == 40 or north["models_commit"] == "unknown"


@requires_models
def test_south_values(south):
    assert south["magnetic_field"]["bx_north_ut"]["value"] == pytest.approx(20.552)
    assert south["arrang_deg"]["value"] == pytest.approx(-4.533)
    assert south["observation_level_m"]["value"] == pytest.approx(2147.0)
    assert south["layout"]["name"] == "1lst"
    assert south["telescopes"][0]["sphere_radius_m"] == pytest.approx(12.5)


@requires_models
def test_sources_are_model_relative_and_exist(north):
    root = si._model_root(MODELS)
    sources = [
        north["observation_level_m"]["source"],
        north["atmosphere"]["source"],
        north["telescopes"][0]["source"]["position"],
    ]
    for rel in sources:
        assert (root / rel).is_file(), rel


@requires_models
@pytest.mark.parametrize("site", ["North", "South"])
def test_default_layout_satisfies_sphere_height(site):
    resolved = si.resolve(site, "8.0.0", None)
    assert resolved["telescopes"]
    assert si.sphere_height_violations(resolved["telescopes"]) == []


@requires_models
def test_atmosphere_table_height_north(north):
    root = si._model_root(MODELS)
    alt, thick = si.read_atmosphere_table(
        root
        / "model_parameters"
        / "OBS-North"
        / "atmospheric_profile"
        / "atmospheric_profile-1.0.0.ecsv"
    )
    height = si.table_height_m(135.794, alt, thick)
    assert 14000.0 < height < 16000.0


@requires_models
def test_match_north_default_is_matched(north):
    matched = si.match(north)
    assert si.blocked_reasons(matched) == []
    assert matched["items"]["magnet"]["c8"] == ["--magnetic-field", "30.909", "23.409"]
    assert matched["items"]["arrang"]["c8"] == ["--arrang", "-4.3167"]
    assert matched["items"]["obslev"]["status"] == si.STATUS_MATCHED
    assert matched["items"]["telescopes"]["status"] == si.STATUS_MATCHED


@requires_models
def test_match_north_with_diagnostic_override_unblocks(north):
    overrides = {
        "c8": {"magnet": ["--diagnostic-magnet"], "arrang": ["--diagnostic-arrang"]}
    }
    assert si.blocked_reasons(si.match(north, overrides=overrides)) == []


@requires_models
def test_main_resolve_and_check(tmp_path):
    out = tmp_path / "resolved-inputs.json"
    assert (
        si.main(
            ["inputs", "--site", "North", "--model-version", "8.0.0", "--out", str(out)]
        )
        == 0
    )
    data = json.loads(out.read_text())
    assert data["schema"] == si.SCHEMA
    # all default North items are expressible in C8 (field and ARRANG options)
    assert si.main(["--check", str(out)]) == 0


def test_main_rejects_unknown_site(tmp_path):
    with pytest.raises(SystemExit):
        si.main(["--site", "Nowhere", "--out", str(tmp_path / "x.json")])
