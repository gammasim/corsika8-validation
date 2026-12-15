# Shower-level C8 vs C7 differences: investigation (2026-12-14)

Scope: four experiments on the shower-level differences listed in `validation-results.md` (density +3–9 %, time RMS −10 to −20 %, Δt ≈ −0.1 ns, 1 TeV proton core excess). C8 code unchanged; image `corsika8-dev-347765a9-wt7e6a6f84.sif` (revision `c8-347765a9-wt7e6a6f84`). Analysis code: `scripts/showers/`.

## Conclusion

- **Explained (step length).** The C8 density excess and the time-RMS deficit in the light pool depend on the C8 tracking step, not on emission physics. With the site field (North, about 38 µT) the deflection cap is active. Reducing `--max-deflection-angle` from 0.2 to 0.002 rad removes the density excess (250–300 m: 1.069 → 1.000) and the RMS deficit (0.849 → 0.975); 0.001 rad gives agreement within the intervals for both. Δt goes to ≈ 0 and the total light ratio to 1.00–1.01.
- **Cost.** At 0.002 rad C8 CPU is 1.44× C7 per 20-shower block (target ≤ 1.5×). At 0.001 rad it is 2.9×. The default is 1.07×.
- **Not a field effect and not a timing-definition effect.** The B ≈ 1 nT series (where the cap is inactive, see below) shows the same excess and deficit. Time zero and bunch-time definitions are identical in both codes for the RMS (Experiment 1).
- **Ruled out as the cause:** emission heights (−84 to +46 m, no trend with r) and the emission-depth distribution (ratio 0.97–1.04 in the bulk). The Xmax difference is not significant. Nmax of e± is +1.9 % [+0.7, +3.1] %, consistent with the light excess.
- **Proton 1 TeV:** muons do not explain the core excess (0.7 muons and 0.07 hadrons per shower within 50 m in C8). The C8 hadron content is higher than C7 (ground ×2.1, profile ×1.2–1.8 at 400–800 g/cm²). The core light itself is not separated by particle type in either code, so the core-excess cause is still open.
- **Not run:** a per-depth count of emitting e± above threshold (no output in either code gives it; needs a C8 segment dump build, which the dev image lacks), and a C7 radial particle list for protons (`MAXPRT 0` in the case).

## Experiment 1: time RMS on identical tracks (full-shower replay)

Data: `results/full-replay/gamma100/light-replay.csv` (C8 emitter on the 55,025 C7 gamma 100 GeV, 20° dump tracks, one shower, one 5 m sphere) against the C7 IACT output of the same shower (`fixtures/c7dump/gamma100/gamma100.iact`). Times relative to the plane front through the core, as in `summary.py` (C7 shift 0 for FIXHEI; C8 times as written). Photon-weighted RMS per bunch.

| Quantity | C7 | C8 |
|---|---|---|
| Bunches | 2737 | 2754 |
| Photons | 13 557 | 13 641 |
| t_mean [ns] | 5.330 | 5.338 |
| t_rms [ns] | 2.392 | 2.600 |

- t_mean difference +0.008 ns (harness value: +0.008 [−0.13, +0.13] ns, one shower).
- RMS ratio C8/C7 = **1.087 [0.858, 1.364]** (bunch bootstrap, 2000 resamples, seed 1, my script `scripts/showers/rms_replay.py`). One shower cannot test a 10–20 % effect. The interval contains both 1.0 and 0.85; the replay does not show the deficit.
- Interpretation: on the replay (C7 tracks with ~11 m e± steps) the RMS agrees within the interval. The deficit appears only when C8 generates its own tracks, which fits a cascade or step-length cause.
- **Timing definition check** (`summary.py`, `readers.py`): both codes use `t_rel = t_code + shift − (p − core)·a / c` with photon-weighted mean and RMS per telescope. C8 shift = 0 (times already relative to |core − injection|/c). C7 shift = 0 for fixed-height starts (lightpool and replay). A fixed-depth shift applies only to `start.mode == fixed_depth` and is a constant, so it does not affect RMS. Bunch granularity is equal in the replay (2737 vs 2754 bunches). No definition difference found.

## Experiment 2: step-length variants

Cases (new, in `cases/lightpool/`): `grid-north-z20-defl{0.05,0.01,0.002,0.001}.json` and `grid-b0-z20-defl{0.05,0.01,0.002}.json`. Each sets `overrides.c8.max_deflection_angle`. 200 showers per variant (10 HTCondor blocks, cluster 18233085–18233091). C7 blocks reused from the base cases (`lightpool.grid-north-z20`, `lightpool.grid-b0-z20`, same C7 config). Seeds derive from the case id, so C8 showers are independent of the base case (statistical comparison only). Relabelled the reused C7 `case_id` to the variant id to pass the harness compare (`scripts/showers/relabel.py`, 192 200 rows, C7 only).

Why the B ≈ 0 series is a null test: `corsika/detail/modules/tracking/TrackingLeapFrogCurved.inl` caps the step at `2 sin θ cos θ · R` only when B ≠ 0. At 1 nT the gyroradius of a 100 GeV e± is ~3×10¹¹ m, so the cap never binds. The North field (~38 µT) makes R ≈ 880 m at 10 GeV, so 0.01 rad caps those steps at ~17 m.

Harness lightpool metrics, 300 m bins (95 % percentile bootstrap over showers; ratio C8/C7; Δt = C8 − C7):

**North field (~38 µT), γ 100 GeV, 20°** (C7 reused)

| Max deflection [rad] | Density 0–50 m | Density 150–200 m | Density 250–300 m | t_rms ratio 250–300 m | Δt 250–300 m [ns] | Light ratio | CPU C8/C7 |
|---|---|---|---|---|---|---|---|
| 0.2 (default) | 1.076 [1.012, 1.139] | 1.070 [1.047, 1.094] | 1.069 [1.048, 1.089] | 0.849 [0.808, 0.893] | −0.17 [−0.58, 0.27] | 1.064 [1.039, 1.089] | 1.07 |
| 0.05 | 1.140 [1.053, 1.228] | 1.085 [1.063, 1.110] | 1.084 [1.067, 1.104] | 0.884 [0.836, 0.934] | +0.16 [−0.34, 0.67] | 1.088 [1.064, 1.114] | 1.66 |
| 0.01 | 1.112 [1.036, 1.192] | 1.072 [1.050, 1.096] | 1.057 [1.040, 1.076] | 0.872 [0.829, 0.919] | −0.03 [−0.51, 0.43] | 1.069 [1.044, 1.093] | 1.55 |
| 0.002 | 1.026 [0.948, 1.112] | 1.015 [0.991, 1.042] | **1.000 [0.981, 1.021]** | 0.975 [0.923, 1.039] | +0.15 [−0.41, 0.73] | 1.008 [0.981, 1.036] | 1.44 |
| 0.001 | 1.016 [0.945, 1.092] | 1.002 [0.982, 1.023] | 1.005 [0.988, 1.023] | 1.029 [0.984, 1.075] | −0.05 [−0.53, 0.39] | 1.004 [0.981, 1.028] | 2.9 |

The 0–50 m t_rms ratio at 0.001 rad is 1.014 [0.937, 1.097]. The Xmax difference (lightpool metric) is −4.1 [−12.9, 5.1] g/cm² at 0.2 and −1.9 [−11.5, 7.6] at 0.001, so it does not follow the step length.

CPU: mean user time per 20-shower block, from `timing.txt` (C7 18.4 s, the same shared pool; timings are noisy).

**B ≈ 1 nT (cap inactive), γ 100 GeV, 20°** (control)

| Max deflection [rad] | Density 250–300 m | t_rms ratio 250–300 m | Light ratio |
|---|---|---|---|
| 0.2 (default) | 1.067 [1.053, 1.082] | 0.837 [0.797, 0.880] | 1.055 [1.036, 1.075] |
| 0.05 | 1.043 [1.026, 1.060] | 0.869 [0.826, 0.915] | 1.035 [1.012, 1.057] |
| 0.01 | 1.058 [1.040, 1.074] | 0.871 [0.827, 0.915] | 1.043 [1.019, 1.066] |
| 0.002 | 1.061 [1.046, 1.076] | 0.872 [0.829, 0.917] | 1.054 [1.035, 1.073] |

The variation (1.043–1.067) is seed-level only, as expected when the cap is inactive. The control is flat, as expected.

Caveat: a single 20-shower block per variant varies by a few per cent, so the 0.05 and 0.01 points (at ~1.06–1.08 in 250–300 m) are not clearly distinct from the default. The 0.002 and 0.001 points are clearly below it. e± step lengths were not measured directly; the image has no `--cher-segment-dump`. The evidence for the step change is the field dependence and the CPU cost.

## Experiment 3: emission heights and longitudinal profiles (legacy γ 100 GeV, 20°, 1000 showers per code)

Source: `raw/c8-347765a9/reference.legacy-g100-z20` (C7 IACT and `.long`; C8 `light.parquet` and `profile.parquet`). Analysis `scripts/showers/exp3.py`, output `results/showers/exp3/exp3.json`. Depth = slant from first interaction, (X_v(h) − X_v(25 km))/cos 20°, X_v from `atmprof1.dat` (a.s.l.). Bootstrap: 2000 resamples over showers, C7 and C8 independent.

| Quantity | C7 | C8 | C8 − C7 [95 %] |
|---|---|---|---|
| Xmax [g/cm²] | 204.1 | 202.5 | −1.6 [−5.7, +2.7] |
| Nmax, e± charged (mean) | 94.6 | 96.4 | ratio 1.019 [1.007, 1.031] |
| Total photons (telescope bunches) | 42.89 M | 44.17 M | ratio 1.030 |
| Profile charged max (190 g/cm²) | 80.4 | 82.7 | +2.9 % |

Photon-weighted emission altitude and depth by telescope distance (C7 | C8):

| r [m] | Emission alt. C7 [m] | Emission alt. C8 [m] | Δ alt. [m] | Emission depth C7 | Emission depth C8 | Δ depth [g/cm²] |
|---|---|---|---|---|---|---|
| 0–50 | 10 848 | 10 879 | +31 | 281.7 | 280.0 | −1.7 |
| 50–100 | 11 108 | 11 154 | +46 | 268.7 | 266.9 | −1.8 |
| 100–150 | 12 053 | 12 079 | +27 | 236.0 | 234.9 | −1.1 |
| 150–200 | 12 458 | 12 373 | −84 | 213.1 | 215.7 | +2.6 |
| 200–250 | 11 284 | 11 262 | −21 | 253.0 | 253.3 | +0.3 |
| 300–400 | 10 797 | 10 839 | +42 | 270.8 | 267.9 | −2.9 |

Emission-depth histogram (20 g/cm² bins, photon-weighted, normalised): C8/C7 ratio is 0.97–1.04 in the bulk (100–400 g/cm²), with bin-level scatter at the tails. Emission heights differ by −84 to +46 m with no trend in r, and depths by ≤ 3 g/cm²; neither is a shift that would explain the excess.

Longitudinal ratio C8/C7 (per-shower profiles on a 10 g/cm² grid, 20 g/cm² bins, ratio of means with 95 % bootstrap, `scripts/showers/exp3.py`):

| Depth bin [g/cm²] | e± charged | γ | μ± |
|---|---|---|---|
| 40–60 | 1.046 [1.009, 1.084] | 1.023 [0.993, 1.054] | 1.49 [0.50, 4.40] |
| 80–100 | 1.039 [1.009, 1.071] | 1.021 [0.993, 1.050] | 1.07 [0.58, 1.98] |
| 120–140 | 1.039 [1.013, 1.065] | 1.035 [1.011, 1.058] | 1.11 [0.68, 1.79] |
| 160–180 | 1.021 [1.001, 1.041] | 1.022 [1.002, 1.041] | 1.19 [0.79, 1.79] |
| 200–220 | 1.027 [1.010, 1.044] | 1.013 [0.996, 1.029] | 1.15 [0.77, 1.73] |
| 240–260 | 1.006 [0.989, 1.021] | 1.006 [0.992, 1.018] | 1.28 [0.86, 1.95] |
| 280–300 | 1.006 [0.987, 1.026] | 1.000 [0.987, 1.012] | 1.18 [0.78, 1.75] |
| 320–340 | 1.008 [0.985, 1.033] | 1.000 [0.985, 1.016] | 1.03 [0.67, 1.58] |

C8 e± and γ are 0–5 % above C7 in the shallow and middle depths, and agree deeper down. The muon intervals are wide (few muons per shower in this sample) and include 1. Nmax and the profile agree with Experiment 3's Nmax ratio.

The first bin (< 40 g/cm²) is not interpreted: the primary photon and first-interaction bookkeeping differ between the outputs.

Not possible with these outputs: a per-depth count of emitting e± above threshold. Neither C8 `profile` nor C7 `.long` has energies, and `light.parquet` has no particle identity.

## Experiment 4: 1 TeV proton (20°, 180 showers per code, block 4 excluded)

C8 block 4 failed (UrQMD `exit`, empty outputs). Block 4 is excluded from both codes. Source `raw/c8-347765a9/shower.legacy-z20-p1000`. Analysis `scripts/showers/exp4.py`, output `results/showers/exp4/exp4.json`; ground check in the same folder.

Longitudinal content, ratio of means C8/C7 with 95 % bootstrap (100 g/cm² bins, C7 values in brackets):

| Depth [g/cm²] | e± charged | μ (±) | hadrons |
|---|---|---|---|
| 0–100 | 1.01 [0.89, 1.14] | 0.93 [0.81, 1.06] (15.1) | 1.25 [1.11, 1.40] (5.6) |
| 200–300 | 1.01 [0.93, 1.09] | 0.92 [0.85, 1.00] (29.1) | 1.00 [0.89, 1.12] (7.3) |
| 400–500 | 1.02 [0.92, 1.13] | 0.96 [0.89, 1.03] (29.3) | 1.21 [1.05, 1.40] (4.9) |
| 500–600 | 1.00 [0.87, 1.15] | 0.99 [0.91, 1.07] (27.3) | 1.43 [1.21, 1.70] (3.3) |
| 600–700 | 1.04 [0.88, 1.24] | 1.02 [0.94, 1.10] (25.0) | 1.59 [1.31, 1.96] (2.3) |
| 700–800 | 1.08 [0.91, 1.29] | 1.02 [0.94, 1.10] (23.0) | 1.77 [1.39, 2.26] (1.5) |

Ground level (C7: last `.long` row, X = 820 g/cm² vertical; C8: `ObservationPlane` particles at 2156 m), per shower, 180 showers each:

| Species | C7 | C8 | C8 within 50 m | C8 50–150 m |
|---|---|---|---|---|
| γ | 46.5 | 50.9 (1.09) | 5.6 | 14.6 |
| e⁺ | 5.8 | 6.4 (1.10) | 1.0 | 1.9 |
| e⁻ | 7.4 | 8.5 (1.15) | 1.1 | 2.6 |
| μ± | 21.4 | 22.0 (1.03) | 0.72 | 2.7 |
| hadrons | 0.94 | 2.0 (2.1) | 0.07 | — |

Xmax (proton): C7 272.8, C8 268.6 g/cm², difference −4.2 [−28.0, +18.7] (not significant). C7 near-core (< 50 m) particle content is not available (`MAXPRT 0`), so the near-core comparison is C8 only.

What this shows:
- Muons do not explain the core excess: C8 has 0.7 μ within 50 m, against 5.6 γ and ~2 e± within 50 m.
- Hadrons reaching the ground are about twice C7 (1.98 vs 0.94 per shower), and the hadron content deeper in the shower is 1.2–1.8× C7 at 400–800 g/cm². The count within 50 m is small (0.07 per shower), so this does not explain the near-core light either.
- Ground EM is +9–15 % in C8, but this is an all-radius total against a C7 total. A radial C7 comparison is needed before it can be linked to the core excess.
- Caveat: the C7 ground hadron count depends on the `HADRONS` definition and the hadron cut (0.3 GeV in both cards); the C8 hadron list is a PDG list (nucleons, π±, K±, K0L, K0S). This is not verified.

## What is still open

1. **Step length:** adopt a step control that is 1.5× CPU or less while removing the excess (for example 0.002 rad at 1.44×, or a cheaper cap at 0.001 rad). Validate on the other fields, the 40° and 60° cases, and protons. Verify the e± step histogram with a segment dump in a dev image that has `--cher-segment-dump`.
2. **Proton core:** run C7 with particle output at observation level (`MAXPRT` > 0 and the DAT particle reader) on the same 1 TeV blocks, for radial muon, EM and hadron content. Check that the C7 `EPOS` tables are the same model as C8 `EPOS-LHC-R`. C8 UrQMD exit: 1 of 10 blocks here, 3 of 20 in the earlier sample.
3. **Emitting e± vs depth:** needs a C8 build with the segment dump for the 100 GeV 20° legacy case, to count emitting e± above threshold per depth.

## Files and data

- Note and scripts: `reports/showers-investigation.md`, `scripts/showers/` (`rms_replay.py`, `exp3.py`, `exp4.py`, `exp2_table.py`, `relabel.py`). Cases: `cases/lightpool/grid-north-z20-defl{0.05,0.01,0.002,0.001}.json`, `cases/lightpool/grid-b0-z20-defl{0.05,0.01,0.002}.json`.
- Raw C8 variant outputs (new, ~6.6 GB): `/lustre/fs24/group/cta/users/maierg/corsika8/raw/c8-347765a9-wt7e6a6f84/lightpool.grid-{north-z20,b0-z20}-defl*/`. C7 blocks are symlinks to the base cases.
- Merged tables and metrics: `/lustre/fs24/group/cta/users/maierg/corsika8/results/showers/exp2/<variant>/` (`metrics.json`, `merged/`). Experiment 3 and 4 outputs: `results/showers/exp3/exp3.json`, `results/showers/exp4/exp4.json`.
- Failed/none: no failed checks except the C8 proton block 4 (UrQMD exit), which was excluded from Experiment 4 for both codes.
