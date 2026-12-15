# Design and interfaces

This file is the contract between the parts of the harness. Change it together with the code.

## Layout

- `cases/<group>/<case>.json`: one scientific test with its gates.
- `suites/<suite>.json`: `{"id": ..., "cases": ["../cases/<group>/<case>.json", ...]}`.
- `fixtures/`: small inputs in Git (segment tables, cards) and `inputs.json`, the manifest of large inputs outside Git (path, sha256, how to make them).
- `src/corsika8_validation/`: shared code (package `corsika8_validation`, CLI `c8val`).
- `containers/apptainer/*.def`: images. `containers/images.json` records each built `.sif` per revision (`path`, `sha256`, `source_revisions`, optional `dev_build`). An optional `extra_argv` list on a C8 entry is appended to every C8 block argv of that revision (recorded in provenance); C7 entries must not have it.
- `containers/htcondor/`: submit templates for seed blocks.
- `tests/`: pytest unit tests (synthetic data only, no CORSIKA run).
- `reports/`: generated reports (Markdown), one directory per revision.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `C8VAL_WORKSPACE` | parent of the repository | directory with `corsika7/`, `corsika8-gm/`, `simtools/`, `simulation-models/`, `obdeect/` |
| `C8VAL_IMAGES` | `/lustre/fs24/group/cta/users/maierg/corsika8/images` | `.sif` files |
| `C8VAL_RAW` | `/lustre/fs24/group/cta/users/maierg/corsika8/raw` | raw outputs |
| `C8VAL_TABLES` | `$C8VAL_WORKSPACE/../../corsika7-interaction-tables/interaction-tables` | C7 interaction tables (bound read-only at `/tables`) |
| `C8VAL_PROPOSAL` | `$C8VAL_RAW/../proposal-tables` | writable C8 PROPOSAL table cache |

All simulation and analysis runs use `apptainer exec --cleanenv`. Unit tests run in `analysis.sif`:
`apptainer exec --cleanenv --bind $PWD --pwd $PWD $C8VAL_IMAGES/analysis.sif python -m pytest`.

## Status and exit codes

`PASS` 0, `FAIL` 1, `ERROR` 2 (execution or configuration), `BLOCKED` 3 (missing prerequisite or unmatched configuration), `INCONCLUSIVE` 4 (interval straddles a tolerance edge: run more showers). `RECORDED` (all checks report-only) exits 0 but validates nothing. A suite takes the worst status of its cases in the order FAIL > ERROR > BLOCKED > INCONCLUSIVE > PASS/RECORDED.

## Decision rule (gates)

Every gated quantity gets a 95 % interval `[lo, hi]` and a tolerance interval `[tlo, thi]`:
ratio gates use `1 ± tol`, difference gates `± tol`, exact gates (counts) `expected ± atol`.
`PASS` if `[lo, hi]` lies inside `[tlo, thi]`; `FAIL` if they are disjoint; otherwise `INCONCLUSIVE`.
Shower intervals come from a percentile bootstrap over independent showers (B = 2000, fixed seed), resampling C7 and C8 separately; a shower keeps all its reuses and telescopes together. Deterministic checks (replay) use the value itself as `[lo, hi]`.

## Case schema

Common keys: `id` (`<group>.<name>`), `name`, `stage` (1–4), `kind`, `description`, `requires` (list of image keys from `images.json` and fixture keys from `fixtures/inputs.json`), `gates` (list), optional `record` (report-only metrics).

Gate: `{"metric": str, "select": {...}, "kind": "ratio"|"difference"|"exact", "tol": float, "unit": str}`.
`select` restricts bins, e.g. `{"r_max_m": 300}` or `{"r_min_m": 300}`.

`kind: "shower"` (stages 1 and 3) adds:

```json
{
  "inputs": {"mode": "legacy"} ,
  "primary": "gamma", "energy_gev": 100, "zenith_deg": 20, "azimuth_deg": 0,
  "start": {"mode": "fixed_height", "height_m": 25000},
  "showers": 1000, "block_size": 50,
  "telescopes": {"x_m": [0, 50, 100, 150, 200, 300, -100], "y_m": [0, 0, 0, 0, 0, 0, 0], "z_m": 12.5, "radius_m": 12.5},
  "reuse": {"n": 1, "radius_m": 0},
  "overrides": {},
  "analysis": {"radial_edges_m": [0, 75, 125, 175, 250, 350], "azimuth_bins": 1}
}
```

- `inputs.mode`: `legacy` (atmprof1, obs level 2156 m, 50 µT along +x, cuts 0.3/0.1/0.02/0.02 GeV, 240–1000 nm, bunch 5) or `site` with `site` (`North`/`South`) and `model_version`, resolved by `c8val inputs` into `resolved-inputs.json`.
- `primary`: `gamma`, `electron`, `positron`, `mu-`, `mu+`, `proton`. C7 codes 1, 3, 2, 6, 5, 14; PDG 22, 11, −11, 13, −13, 2212.
- `start.mode`: `fixed_height` (C7 `FIXHEI`, C8 `--injection-height --force-interaction`), `fixed_depth` (C7 `FIXCHI` with `depth_gcm2`, C8 `--injection-height` with `height_m`, no forcing, C7 time shift applied), `production` (no fixed start).
- `overrides`: explicit diagnostic changes, recorded in provenance, e.g. `{"c8": {"max_deflection_angle": 0.001}, "c7": {"ecuts": [0.3, 0.1, 1, 1]}}`.
- Hadronic models (protons): EPOS-LHC-R + UrQMD with the transition at 79.4328 GeV in both codes (C7 `HILOW 79.4328`, C8 `-M EPOS-LHC-R -T 79.4328`).

`kind: "replay"` (stage 2) adds `segments` (fixture key or path to a segment table) and `emitters` (`["c7-dump", "c8", "reference"]`).
`kind: "build"` (stage 1, C7 generic vs optimised) compares two C7 images on the same case.
`kind: "response"` (stage 4) adds `samples` (shower case ids) and `obdeect` settings.

## Run layout

Raw output: `$C8VAL_RAW/<revision>/<case_id>/<code>/block-<NNN>/` with `code` in `c7`, `c7-generic`, `c7-opt`, `c8`.
`revision` is the key of the image set in `containers/images.json` (e.g. `c8-347765a9`).
Each block directory holds the inputs (card or argv), logs, raw outputs, `provenance.json` and `summary.parquet`.
A block is complete when `provenance.json` has `"status": "done"` and `summary.parquet` exists. Merging reads only complete blocks; the run tool resubmits only missing or failed blocks.

Seeds: `block_seed(case_id, code_family, block)` = `int(sha256(f"{case_id}:{block}")[:8], 16) % 800_000_000 + 1`; C7 uses `SEED k (seed + k) 0` for k = 1..4 (below 900 000 000), C8 `-s seed`. C7 and C8 get the same base seed (independent generators anyway). Shower ids: `block * block_size + i` (i from 0). Merging rejects duplicate `(code, shower_id)` and duplicate seeds.

`provenance.json`: case id, code, block, seed, image key and sha256, code revisions, `resolved-inputs.json` sha256, argv or card, overrides, host, start/end time, wall time (s), CPU time (s, from `/usr/bin/time` or `resource`), exit code, status.

## Summary tables

`summary.parquet`, one row per shower, reuse and telescope:
`code, case_id, block, shower_id, reuse_id, tel_id, tel_x_m, tel_y_m, tel_z_m, tel_r_m, offset_x_m, offset_y_m, photons, density_m2, t_mean_ns, t_rms_ns, emission_alt_m, area_weight`.
`density_m2 = photons / (π r²)`. Positions are in the CORSIKA7 frame (x north, y west, z up, origin at the core on the observation level); C8 values are mapped to it.
Times are photon-weighted and relative to a plane front moving at c along the shower axis that passes the core at t = 0: `t_rel = t_code + shift_code − ((p − core) · a)/c`, with `a` the unit propagation direction and `p` the photon position as written (plane through the sphere centre). `shift_code` is 0 except for C7 with `FIXCHI`: (120 km − h_start)/cos θ / c.

`showers.parquet`, one row per shower: `code, case_id, block, shower_id, xmax_gcm2, nmax, photons_total` (missing values NaN).

## Segment table (stage 2), version 1

CSV with header plus `<name>.meta.json`. Units m, ns, GeV. One row per track segment:
`event_id, track_id, segment, pdg, charge, mass_gev, x0, y0, z0, x1, y1, z1, ux, uy, uz, e0, e1, t0, t1, path_length, weight, n0, n1, flags`.
`(ux, uy, uz)` is the unit mean direction as recorded; `z` is the altitude a.s.l.; `e0, e1` are total energies; `path_length` is the track length, kept separately from the chord `|x1 − x0|`; `n0, n1` are refractive indices at the end points.
`flags` bits: 1 end-point directions unavailable, 2 refractive index unavailable (NaN), 4 synthetic.
Metadata: `schema` (`"c8val-segments"`), `version` (1), `generator`, `source` (file, sha256, code revision), `frame` (`"x north, y west, z up; origin core at observation level, z altitude a.s.l."`, or for C7 dumps the C7 tracking frame `"x north, y west, z up; origin below the primary start point, z altitude a.s.l."`), `time_zero`, `atmosphere` (file and sha256), `observation_level_m`, `units`.

Emission table (output of each emitter), one row per bunch: `event_id, track_id, segment, substep, photons, x, y, z, t, cx, cy, cz, cos_cone` (cos of the angle to the segment mean direction).
The emission sidecar `<name>.meta.json` (`schema` `"c8val-emission"`) lists per segment `substeps` (MSTEPC), `status` and, for the reference, `loopfl` and `cyield_per_cm`; sub-step counts are compared from it.
Replay gates: equal sub-step and bunch counts per segment, relative total yield difference ≤ 1 %, |Δ cos_cone| ≤ 1e-6, |Δt| ≤ 1e-6 ns, plus the near-threshold absolute sin²θ limits of the C8 replay test.
