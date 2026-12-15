"""Unit tests for corsika8_validation.response with synthetic inputs (no obdeect needed)."""

import json

import numpy as np
import pytest

from corsika8_validation import gates, response

GATES = [
    {"metric": "hillas_size_ratio", "kind": "ratio", "tol": 0.02, "unit": "1"},
    {"metric": "hillas_width_ratio", "kind": "ratio", "tol": 0.02, "unit": "1"},
    {"metric": "hillas_length_ratio", "kind": "ratio", "tol": 0.02, "unit": "1"},
    {"metric": "trigger_rate_ratio", "kind": "ratio", "tol": 0.05, "unit": "1"},
]


def _gaussian_image(sigma_major, sigma_minor, angle, n=60, pitch=0.01):
    grid = (np.arange(n) - n / 2) * pitch
    x, y = np.meshgrid(grid, grid)
    x, y = x.ravel(), y.ravel()
    u = x * np.cos(angle) + y * np.sin(angle)
    v = -x * np.sin(angle) + y * np.cos(angle)
    q = 1000.0 * np.exp(-0.5 * ((u / sigma_major) ** 2 + (v / sigma_minor) ** 2))
    return x, y, q


def test_hillas_recovers_elliptical_gaussian():
    x, y, q = _gaussian_image(0.12, 0.04, np.deg2rad(30.0))
    h = response.hillas(x, y, q)
    assert h["size"] == pytest.approx(q.sum())
    assert h["length"] == pytest.approx(0.12, rel=0.02)
    assert h["width"] == pytest.approx(0.04, rel=0.02)
    assert h["psi"] == pytest.approx(np.deg2rad(30.0), abs=0.01)
    assert h["cog_x"] == pytest.approx(0.0, abs=1e-3)  # grid is offset by half a pitch


def test_hillas_rejects_empty_and_negative_images():
    x = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        response.hillas(x, x, np.zeros(2))
    with pytest.raises(ValueError):
        response.hillas(x, x, np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        response.hillas(x, x[:1], np.ones(2))


def _ecsv(altitudes, wavelengths, h2_km):
    lines = [
        "# %ECSV 1.0",
        "# meta: !!omap",
        "# - observatory_level: !astropy.units.Quantity",
        "#     unit: &id001 !astropy.units.Unit {unit: km}",
        f"#     value: {h2_km}",
        "wavelength altitude extinction",
    ]
    for wl in wavelengths:
        for k, h in enumerate(altitudes):
            lines.append(f"{wl} {h} {0.1 * (k + 1) + 0.001 * wl:.6f}")
    return "\n".join(lines) + "\n"


def test_transmission_conversion_keeps_values_and_header(tmp_path):
    src = tmp_path / "t.ecsv"
    src.write_text(_ecsv([2.206, 2.256, 2.356], [200, 201], 2.156), encoding="utf-8")
    text = response.transmission_table_from_ecsv(src, 2156.0)
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == 2
    head = next(ln for ln in text.splitlines() if ln.startswith("# H2="))
    assert "H2= 2.156000" in head and "H1= 2.206000 2.256000 2.356000" in head
    first = lines[0].split()
    assert float(first[0]) == 200.0
    assert float(first[1]) == pytest.approx(0.1 + 0.2)  # 0.1 * 1 + 0.001 * 200


def test_transmission_conversion_rejects_site_mismatch(tmp_path):
    src = tmp_path / "t.ecsv"
    src.write_text(_ecsv([2.206], [200], 2.156), encoding="utf-8")
    with pytest.raises(response.ResponseError, match="does not match"):
        response.transmission_table_from_ecsv(src, 2000.0)


def test_transmission_conversion_marks_top_gaps_and_rejects_inner_gaps(tmp_path):
    # wavelength 201 lacks the top altitude (allowed, marked missing); 200 lacks the lowest (error)
    text = (
        "\n".join(
            ln
            for ln in _ecsv([2.206, 2.256], [200, 201], 2.156).splitlines()
            if not ln.startswith("201 2.256")
        )
        + "\n"
    )
    src = tmp_path / "t.ecsv"
    src.write_text(text, encoding="utf-8")
    out = response.transmission_table_from_ecsv(src, 2156.0)
    row = next(ln for ln in out.splitlines() if ln.split()[:1] == ["201"]).split()
    assert float(row[2]) == response.MISSING_TAU
    inner = (
        "\n".join(
            ln
            for ln in _ecsv([2.206, 2.256], [200, 201], 2.156).splitlines()
            if not ln.startswith("200 2.206")
        )
        + "\n"
    )
    src.write_text(inner, encoding="utf-8")
    with pytest.raises(response.ResponseError, match="lacks an altitude"):
        response.transmission_table_from_ecsv(src, 2156.0)


def test_synthetic_camera_is_consistent():
    cam = response.synthetic_camera_model(radius_m=0.5, pitch_m=0.05)
    n = len(cam["pixels"]["x"])
    assert n > 50
    for key, col in cam["pixels"].items():
        assert len(col) == n, key
    assert cam["trigger"]["groups"][0]["pixels"] == list(range(n))
    assert cam["schema"] == "obdeect.camera.model"


def _npz(path, events, triggered, pe):
    np.savez_compressed(
        path,
        event=np.asarray(events, dtype=np.int64),
        triggered=np.asarray(triggered, dtype=bool),
        pe_pixel=np.asarray(pe, dtype=np.uint32),
    )


def test_images_from_npz_counts_triggers_and_pads_showers(tmp_path):
    cam = response.synthetic_camera_model(radius_m=0.5, pitch_m=0.05)
    x = np.asarray(cam["pixels"]["x"])
    y = np.asarray(cam["pixels"]["y"])
    n = len(x)
    bright = np.zeros(n)
    bright[np.argmin(x**2 + y**2)] = 100.0
    bright[np.argmin((x - 0.05) ** 2 + y**2)] = 80.0
    faint = np.zeros(n)
    faint[0] = 2.0
    path = tmp_path / "c.npz"
    _npz(path, [1, 1, 2], [True, False, True], [bright, faint, bright])
    out = response.images_from_npz(path, x, y, n_showers=4)
    assert len(out["triggers"]) == 4
    assert [float(t[0]) for t in out["triggers"]] == [1.0, 1.0, 0.0, 0.0]
    assert out["hillas"]["size"][0].size == 1  # shower 1: one triggered bright image
    assert out["hillas"]["size"][1].size == 1  # shower 2: the bright one
    assert out["hillas"]["size"][2].size == 0  # padded shower
    assert out["hillas"]["size"][0][0] == pytest.approx(180.0)


def test_images_from_npz_rejects_pixel_mismatch(tmp_path):
    path = tmp_path / "c.npz"
    _npz(path, [1], [True], np.ones((1, 5)))
    with pytest.raises(response.ResponseError, match="pixels"):
        response.images_from_npz(path, np.zeros(4), np.zeros(4), n_showers=1)


def _shower_images(rng, n_showers, scale=1.0, trig_rate=2.0):
    hil = {"size": [], "width": [], "length": []}
    trig = []
    for _ in range(n_showers):
        k = rng.poisson(trig_rate)
        trig.append(np.array([float(k)]))
        hil["size"].append(scale * rng.uniform(50, 150, k))
        hil["width"].append(scale * rng.uniform(0.05, 0.1, k))
        hil["length"].append(scale * rng.uniform(0.1, 0.2, k))
    return {"triggers": trig, "hillas": hil}


def test_compare_identical_samples_pass():
    rng = np.random.default_rng(1)
    c7 = _shower_images(rng, 4000)
    c8 = {
        "triggers": [t.copy() for t in c7["triggers"]],
        "hillas": {k: [v.copy() for v in vs] for k, vs in c7["hillas"].items()},
    }
    res = response.compare_images(c7, c8, GATES, n_boot=200)
    assert res["gates"]["status"] == gates.PASS
    for row in res["rows"]:
        assert row["value"] == pytest.approx(1.0)


def test_compare_scaled_size_fails():
    rng = np.random.default_rng(2)
    c7 = _shower_images(rng, 4000)
    c8 = {
        "triggers": c7["triggers"],
        "hillas": {
            "size": [v * 1.2 for v in c7["hillas"]["size"]],
            "width": c7["hillas"]["width"],
            "length": c7["hillas"]["length"],
        },
    }
    res = response.compare_images(c7, c8, GATES, n_boot=200)
    by = {g["metric"]: g["status"] for g in res["gates"]["gates"]}
    assert by["hillas_size_ratio"] == gates.FAIL
    assert by["hillas_width_ratio"] == gates.PASS


def test_compare_few_images_is_inconclusive():
    rng = np.random.default_rng(3)
    c7 = _shower_images(rng, 20, trig_rate=0.5)
    c8 = _shower_images(rng, 20, trig_rate=0.5)
    res = response.compare_images(c7, c8, GATES, n_boot=100)
    by = {g["metric"]: g["status"] for g in res["gates"]["gates"]}
    assert by["hillas_size_ratio"] == gates.INCONCLUSIVE


def test_trigger_rate_ratio_value():
    c7 = [np.array([1.0]), np.array([1.0]), np.array([0.0]), np.array([0.0])]
    c8 = [np.array([2.0]), np.array([1.0]), np.array([0.0]), np.array([0.0])]
    # C7: 2 triggers in 4 showers; C8: 3 triggers in 4 showers
    assert response.trigger_rate_ratio(c7, c8) == pytest.approx(1.5)


def test_run_blocked_without_optical_and_camera(tmp_path, monkeypatch):
    def fake_run(cmd, out_path=None, log=None):
        if log is not None:
            log.append(" ".join(cmd))
        if out_path is not None:
            out_path.write_bytes(b"")

    monkeypatch.setattr(response, "_run", fake_run)
    monkeypatch.setattr(response, "_events_in_stream", lambda pst, log: 1)
    case = tmp_path / "case.json"
    case.write_text(
        json.dumps(
            {
                "id": "response.test",
                "name": "t",
                "stage": 4,
                "kind": "response",
                "description": "d",
                "samples": ["x"],
                "obdeect": {"telescope": "LSTN-01"},
                "commands": [],
                "gates": GATES,
            }
        ),
        encoding="utf-8",
    )
    c7 = tmp_path / "c7" / "block-000"
    c7.mkdir(parents=True)
    (c7 / "telescope.iact").write_bytes(b"")
    c8 = tmp_path / "c8" / "block-000" / "out" / "cherenkov"
    c8.mkdir(parents=True)
    (c8 / "light.parquet").write_bytes(b"")
    args = response.parser().parse_args(
        [
            "--case",
            str(case),
            "--c7-root",
            str(tmp_path / "c7"),
            "--c8-root",
            str(tmp_path / "c8"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    result = response.run_response(args)
    assert result["stages"]["optics"]["status"] == gates.BLOCKED
    assert "optical model" in result["stages"]["optics"]["reason"]
    assert result["stages"]["camera"]["status"] == gates.BLOCKED
    assert result["stages"]["propagate"]["status"] == gates.BLOCKED
    assert result["status"] == gates.BLOCKED
    assert (tmp_path / "out" / "response.json").exists()
