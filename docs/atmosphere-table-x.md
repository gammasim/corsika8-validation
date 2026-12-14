# Thickness column of the North and South atmosphere tables

For the simulation-models maintainers. The thickness column X of the site tables does not
equal the integral of their density column, as C8 integrates it.

## Inputs

- North: `scratch/site/atmospheric_profile-1.0.0.dat` (simulation model 8.0.0), 55 rows, 0 to 120 km.
- South: `scratch/site-south/atmospheric_profile-1.0.0.dat`, same format, 55 rows.
- Control: `corsika7/bernlohr/atmprof1.dat` (C7 legacy), 50 rows.
- Columns: altitude [km], density [g/cm^3], thickness X [g/cm^2], n-1. The rows at 48, 50 and 55 km
  (North and South) and 47.5, 50 km (atmprof1) bracket the profile switch-over near 51 km.
- Scratch location: `/lustre/fs24/group/cta/users/maierg/corsika8/scratch/`.

## Two integrals of the density column

- **C8 scheme** (`FlatInterpolatedMedium`, corsika8-gm `corsika/detail/media/density_and_composition/FlatInterpolatedMedium.inl`):
  log10(rho) is linear in log10(R_E + h) between rows, R_E = 6371 km. The C8 density is
  reproduced to 3e-12 relative at 2 to 100 km. X is the trapezoid integral on a 1 m grid.
- **Spline scheme**: natural cubic spline of ln(rho) through the rows (the C7 `rpolator` scheme).

## Results (X_table minus integral, dX in g/cm^2; relative to the integral)

| h [km] | North dX | North rel (C8) | North rel (spline) | South dX | South rel (C8) | atmprof1 rel (C8) |
|---|---|---|---|---|---|---|
| 0 | +0.336 | +3.2e-4 | -4e-7 | +0.230 | +2.2e-4 | +8e-6 |
| 10 | +0.103 | +3.6e-4 | -6e-7 | +0.105 | +3.6e-4 | +7e-6 |
| 20 | -0.018 | -3.2e-4 | -9e-7 | -0.025 | -4.3e-4 | -1e-5 |
| 30 | -0.013 | -1.1e-3 | -3e-6 | -0.013 | -1.1e-3 | -1e-5 |
| 40 | -0.010 | -3.4e-3 | +2e-6 | -0.010 | -3.6e-3 | +2e-5 |
| 48 | -0.011 | -1.25e-2 | -1e-7 | -0.012 | -1.3e-2 | |
| 50 | -0.012 | **-1.80e-2** | +3e-7 | -0.013 | **-1.90e-2** | -4e-5 |
| 55 | +0.003 | +8.5e-3 | +8e-7 | +0.003 | +8.9e-3 | -5e-5 |
| 60 | +0.0004 | +2.2e-3 | -2e-7 | +0.0004 | +2.2e-3 | -5e-5 |
| 80 | +8e-6 | +9e-4 | +8e-5 | +8e-6 | +9e-4 | -9e-5 |
| 100 | +8e-8 | +2.8e-4 | +2.7e-3 | +8e-8 | +2.8e-4 | +8e-5 |

Maxima over 2 to 100 km (table rows):

| Table | max abs dX below 20 km | max rel to C8 scheme, 2 to 100 km | max rel to spline, 2 to 100 km |
|---|---|---|---|
| North | 0.336 g/cm^2 | 1.79 % (50 km) | 0.27 % (100 km) |
| South | 0.230 g/cm^2 | 1.90 % (50 km) | 0.27 % (100 km) |
| atmprof1 | 0.0086 g/cm^2 | 9.2e-5 | 0.59 % |

Slant depth at the observation level (2156 m North and atmprof1, 2147 m South), X_table minus
X_C8-scheme, divided by cos(zenith), flat geometry, g/cm^2:

| Table | 20 deg | 40 deg | 60 deg |
|---|---|---|---|
| North | 0.124 | 0.152 | 0.232 |
| South | 0.140 | 0.171 | 0.262 |
| atmprof1 | 0.014 | 0.017 | 0.026 |

## Observations

- The North and South X columns agree with the spline integral of their own density to 1e-6
  up to 60 km. C8's scheme differs by up to 1.8 % to 1.9 % at 48 to 55 km, which is where the
  density slope changes at the profile switch-over. The density values at the rows are the same
  in both schemes; the difference is between the rows.
- atmprof1 is the other way round: its X column agrees with the C8 scheme (9e-5) and not with
  the spline (up to 0.6 %). So the two tables do not use the same convention for X.
- The C8 density equals the table at the rows (round-off) for all three tables.

## Requested from the maintainers

1. State how the thickness column is defined (integral of which density interpolation).
2. Check the North and South rows between 48 and 55 km (the 50 km and 55 km rows, and whether
   a row at about 51 km is missing). Either X or the density should follow from the other.
3. Confirm the observation level used for South (2147 m).

## Reproduction

C8 dump (dev build `c8dev-atmosphere`, see the results folder), then the comparison:

    bash scripts/in-analysis.sh python -m corsika8_validation atmosphere \
      --c8-dir /lustre/fs24/group/cta/users/maierg/corsika8/results/atmosphere/c8-dev-atmosphere/north \
      --atmprof /lustre/fs24/group/cta/users/maierg/corsika8/results/atmosphere/c8-dev-atmosphere/north/input-atmprof.dat \
      --obslev 2156 --out <dir>

The per-row values are in `metrics.json` (`table_x_vs_rho_integral_reldiff`, bins `h_km`).
