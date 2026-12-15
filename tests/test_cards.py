import pytest

from corsika8_validation.cards import (
    C7_BINARY,
    C8_ATMOSPHERE_IMAGE,
    C8_BINARY,
    ConfigError,
    UnmatchedConfig,
    build_block,
    main,
)
from corsika8_validation.seeds import block_seed, c7_seed_lines

LEGACY = {
    "id": "legacy.g100-z20",
    "kind": "shower",
    "primary": "gamma",
    "energy_gev": 100,
    "zenith_deg": 20,
    "azimuth_deg": 0,
    "start": {"mode": "fixed_height", "height_m": 25000},
    "showers": 50,
    "block_size": 50,
    "inputs": {"mode": "legacy"},
}

# run-c7.sh (defaults) for E=100, zenith 20, N=50, FIXHEI 25000 m, block 0; the EPOPAR and DATDIR
# lines use /tables/ (the image mount) instead of /run/tables/.
TABLES = [
    "EPOPAR fname pathnx /tables/",
    "EPOPAR fname inics /tables/epos.inics",
    "EPOPAR fname iniev /tables/epos.iniev",
    "EPOPAR fname inirj /tables/epos.inirj",
    "EPOPAR fname initl /tables/epos.initl",
    "EPOPAR fname hpf /tables/tables.dat",
    "EPOPAR fname check none",
    "EPOPAR fname histo none",
    "EPOPAR fname data none",
    "EPOPAR fname copy none",
    "DATDIR /tables/",
]


def legacy_card_lines(seed):
    return [
        "RUNNR 1",
        "EVTNR 1",
        "NSHOW 50",
        "PRMPAR 1",
        "ESLOPE -2.0",
        "ERANGE 100 100",
        "THETAP 20 20",
        "PHIP 0. 0.",
        "VIEWCONE 0. 0.",
        *c7_seed_lines(seed),
        "OBSLEV 215600.",
        "ATMOSPHERE 99 Y",
        "IACT ATMOFILE atmprof1.dat",
        "IACT impact_correction off",
        "MAGNET 50.0 0.0",
        "ARRANG 0.",
        "ECUTS 0.3 0.1 0.02 0.02",
        "CERSIZ 5.",
        "CWAVLG 240. 1000.",
        "CERFIL 0",
        "CSCAT 1 0. 0.",
        "TELESCOPE 0.0 0.0 1250.0 1250.0",
        "TELESCOPE 5000.0 0.0 1250.0 1250.0",
        "TELESCOPE 10000.0 0.0 1250.0 1250.0",
        "TELESCOPE 15000.0 0.0 1250.0 1250.0",
        "TELESCOPE 20000.0 0.0 1250.0 1250.0",
        "TELESCOPE 30000.0 0.0 1250.0 1250.0",
        "TELESCOPE -10000.0 0.0 1250.0 1250.0",
        "LONGI T 10. F T",
        "MAXPRT 0",
        "FIXHEI 2500000.0 0",
        "TSTART T",
        "MUADDI F",
        "MUMULT T",
        "ECTMAP 1.e6",
        *TABLES,
        "DIRECT ./",
        "TELFIL telescope.iact",
        "EXIT",
    ]


def test_legacy_c7_card_matches_run_c7():
    b = build_block(LEGACY, "c7", 0)
    assert b.card.splitlines() == legacy_card_lines(
        block_seed("legacy.g100-z20", "c7", 0)
    )
    assert b.overrides == []
    assert b.time_shift_ns == 0.0
    assert b.binary == C7_BINARY


def test_legacy_c8_argv_matches_run_c8():
    seed = block_seed("legacy.g100-z20", "c8", 0)
    b = build_block(LEGACY, "c8", 0)
    assert b.argv == [
        "-E",
        "100",
        "-p",
        "22",
        "-z",
        "20",
        "-a",
        "0",
        "-s",
        str(seed),
        "-N",
        "50",
        "--atmosphere",
        C8_ATMOSPHERE_IMAGE,
        "--observation-level",
        "2156",
        "--magnetic-field",
        "50",
        "0",
        "--arrang",
        "0",
        "--injection-height",
        "25000",
        "--force-interaction",
        "--emcut",
        "0.02",
        "--mucut",
        "0.1",
        "--hadcut",
        "0.3",
        "--cher-obs-radius",
        "12.5",
        "--cher-obs-z",
        "12.5",
        "--cher-obs-x",
        "0",
        "50",
        "100",
        "150",
        "200",
        "300",
        "-100",
        "--cher-wlmin",
        "240",
        "--cher-wlmax",
        "1000",
        "--cher-bunch",
        "5",
        "--cher-refraction",
        "true",
        "--cher-scatter-n",
        "1",
        "--cher-scatter-x",
        "0",
        "-f",
        "out",
    ]
    assert b.binary == C8_BINARY
    assert b.card is None


def test_muon_fixed_depth():
    case = {
        **LEGACY,
        "id": "legacy.mu20",
        "primary": "mu-",
        "energy_gev": 20,
        "start": {"mode": "fixed_depth", "depth_gcm2": 135.794, "height_m": 15001.15},
    }
    c7 = build_block(case, "c7", 0)
    lines = c7.card.splitlines()
    assert "FIXCHI 135.794" in lines
    assert not any(line.startswith("FIXHEI") for line in lines)
    assert "PRMPAR 6" in lines
    assert c7.time_shift_ns == pytest.approx(372715.99, abs=0.05)
    c8 = build_block(case, "c8", 0)
    assert c8.argv[c8.argv.index("-p") + 1] == "13"
    assert "--force-interaction" not in c8.argv
    assert c8.argv[c8.argv.index("--injection-height") + 1] == "15001.15"


def test_production_start_has_no_fixed_start_and_impact_on():
    case = {**LEGACY, "id": "prod.g100", "start": {"mode": "production"}}
    c7 = build_block(case, "c7", 0).card
    assert not any(line.startswith(("FIXHEI", "FIXCHI")) for line in c7.splitlines())
    assert "IACT impact_correction off" not in c7
    argv = build_block(case, "c8", 0).argv
    assert "--force-interaction" not in argv
    assert argv[argv.index("--injection-height") + 1] == "120000"


def test_proton_hadronic_settings():
    case = {**LEGACY, "id": "legacy.p100", "primary": "proton"}
    assert "HILOW 79.4328" in build_block(case, "c7", 0).card.splitlines()
    argv = build_block(case, "c8", 0).argv
    i = argv.index("-M")
    assert argv[i : i + 4] == ["-M", "EPOS-LHC-R", "-T", "79.4328"]
    assert argv[argv.index("-p") + 1] == "2212"


def test_reuse_and_max_bunches_and_telescope_y():
    case = {
        **LEGACY,
        "id": "reuse.g100",
        "reuse": {"n": 20, "radius_m": 500},
        "max_bunches": 1000,
        "telescopes": {"x_m": [0, 50], "y_m": [0, 10], "z_m": 12.5, "radius_m": 12.5},
    }
    lines = build_block(case, "c7", 0).card.splitlines()
    assert "CSCAT 20 50000. 0." in lines
    assert "IACT MAX_BUNCHES 1000" in lines
    assert "TELESCOPE 5000.0 1000.0 1250.0 1250.0" in lines
    argv = build_block(case, "c8", 0).argv
    assert argv[argv.index("--cher-scatter-n") + 1] == "20"
    assert argv[argv.index("--cher-scatter-x") + 1] == "500"
    assert argv[argv.index("--cher-max-bunches") + 1] == "1000"
    assert argv[argv.index("--cher-obs-y") + 1 : argv.index("--cher-obs-y") + 3] == [
        "0",
        "10",
    ]


def test_overrides_are_applied_and_recorded():
    case = {
        **LEGACY,
        "id": "ov.g100",
        "overrides": {
            "c8": {"max_deflection_angle": 0.001},
            "c7": {"ecuts": [0.3, 0.1, 1, 1]},
        },
    }
    c7 = build_block(case, "c7", 0)
    assert "ECUTS 0.3 0.1 1. 1." in c7.card.splitlines()
    assert c7.overrides == [
        {
            "code": "c7",
            "key": "ecuts",
            "default": [0.3, 0.1, 0.02, 0.02],
            "value": [0.3, 0.1, 1, 1],
        }
    ]
    c8 = build_block(case, "c8", 0)
    i = c8.argv.index("--max-deflection-angle")
    assert c8.argv[i + 1] == "0.001"
    assert [r["key"] for r in c8.overrides] == ["max_deflection_angle"]


def test_unknown_override_refused():
    case = {**LEGACY, "overrides": {"c8": {"no_such_setting": 1}}}
    with pytest.raises(ConfigError):
        build_block(case, "c8", 0)


def test_unknown_case_key_refused():
    with pytest.raises(ConfigError):
        build_block({**LEGACY, "showrs": 10}, "c7", 0)


def test_unmatched_settings_refused():
    # C8 has one em cut for electrons, positrons and photons
    with pytest.raises(UnmatchedConfig):
        build_block({**LEGACY, "cuts_gev": {"gamma": 0.05, "em": 0.02}}, "c8", 0)
    # the C7 card always uses refraction
    with pytest.raises(UnmatchedConfig):
        build_block({**LEGACY, "cherenkov": {"refraction": False}}, "c7", 0)


def test_c7_raises_low_telescopes_so_z_below_radius_is_refused():
    # C7 (IACT grid mode) raises a telescope whose sphere reaches below the ground; C8 does not
    case = {
        **LEGACY,
        "telescopes": {"x_m": [0], "y_m": 0.0, "z_m": 5.0, "radius_m": 10.0},
    }
    with pytest.raises(UnmatchedConfig):
        build_block(case, "c7", 0)
    with pytest.raises(UnmatchedConfig):
        build_block(case, "c8", 0)
    ok = {
        **LEGACY,
        "telescopes": {"x_m": [0], "y_m": 0.0, "z_m": 10.0, "radius_m": 10.0},
    }
    build_block(ok, "c7", 0)
    build_block(ok, "c8", 0)


def test_site_mode_needs_resolved_inputs():
    case = {**LEGACY, "inputs": {"mode": "site", "site": "North", "model_version": "x"}}
    with pytest.raises(ConfigError):
        build_block(case, "c7", 0)
    resolved = {"atmosphere": "/tmp/atm.dat", "observation_level_m": 2000.0}
    b = build_block(case, "c7", 0, resolved=resolved)
    assert "IACT ATMOFILE atmosphere.dat" in b.card.splitlines()
    assert "--observation-level" in build_block(case, "c8", 0, resolved=resolved).argv


def test_cards_main_prints_card(capsys, tmp_path):
    f = tmp_path / "case.json"
    import json

    f.write_text(json.dumps(LEGACY))
    assert main(["--case", str(f), "--code", "c7", "--block", "0"]) == 0
    assert "NSHOW 50" in capsys.readouterr().out
    assert main(["--case", str(f), "--code", "c8", "--block", "0"]) == 0
    assert "--cher-scatter-n 1" in capsys.readouterr().out


def test_block_out_of_range():
    with pytest.raises(ConfigError):
        build_block(LEGACY, "c7", 1)


def test_field_and_arrang_reach_both_codes():
    case = {**LEGACY, "magnetic_field_ut": [30.909, 23.409], "arrang_deg": -4.3167}
    card = build_block(case, "c7", 0).card.splitlines()
    assert "MAGNET 30.909 23.409" in card
    assert "ARRANG -4.3167" in card
    argv = build_block(case, "c8", 0).argv
    i = argv.index("--magnetic-field")
    assert argv[i + 1 : i + 3] == ["30.909", "23.409"]
    assert argv[argv.index("--arrang") + 1] == "-4.3167"


def test_site_mode_reads_nested_resolved_inputs(tmp_path):
    atm = tmp_path / "atm.dat"
    atm.write_text("# atm\n")
    resolved = {
        "atmosphere": {"path": str(atm), "c7_file": "atm.dat"},
        "observation_level_m": {"value": 2147.0},
        "magnetic_field": {
            "bx_north_ut": {"value": 20.552},
            "bz_down_ut": {"value": -9.367},
        },
        "arrang_deg": {"value": -4.533},
    }
    case = {
        **LEGACY,
        "inputs": {"mode": "site", "site": "South", "model_version": "8.0.0"},
    }
    card = build_block(case, "c7", 0, resolved=resolved).card.splitlines()
    assert "MAGNET 20.552 -9.367" in card and "ARRANG -4.533" in card
    assert "OBSLEV 214700." in card
