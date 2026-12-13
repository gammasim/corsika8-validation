# Site inputs (stage 3)

`c8val inputs` resolves the C7 site and array settings of one production from the model
checkout and writes `resolved-inputs.json`. The resolver reads the JSON and ECSV files directly
(`src/corsika8_validation/site_inputs.py`); it does not run simtools.

## Inputs

- Model checkout: `$C8VAL_WORKSPACE/simulation-models/simulation-models` (contains
  `model_parameters/` and `productions/`), or `--models-dir`. The commit of its `HEAD` is
  recorded in the output. Large model data stay out of Git.
- Production 8.0.0. Site tables: `productions/8.0.0/OBS-<site>.json`; globals:
  `productions/8.0.0/configuration_corsika.json`; telescopes: `productions/8.0.0/<element>.json`
  (with `design_model`).

## Conventions

- Field: `bx_north_ut` horizontal along C7 x (magnetic north). `bz_down_ut` vertical, positive
  downwards (CORSIKA7 `MAGNET BZ`). `bz_up_ut = -bz_down_ut` for z-up frames.
- Frame of positions: C7 frame (x north, y west, z up), origin at the core on the observation
  level, as simtools writes `array_element_position_ground` unchanged into `TELESCOPE`.
- Sphere: centre at `z_m`, radius `sphere_radius_m` (C7 requires z >= r). Radius from the design
  model `telescope_sphere_radius`.
- Energy cuts: `[hadron, muon, electron, photon]` GeV (C7 `ECUTS`).
- Layout: `--layout NAME`; default is the first entry of the site's `array_layouts`
  (`LSTN-01` North, `1lst` South). Confirm this default.

## Example outputs

`resolved-North.json` and `resolved-South.json` (default layouts, models at commit f7c1df06) are
written when the resolver is run:

```
apptainer exec --cleanenv --bind $PWD --pwd $PWD/corsika8-validation \
  /lustre/fs24/group/cta/users/maierg/corsika8/images/analysis.sif \
  env PYTHONPATH=src python -m corsika8_validation.site_inputs --site North --out fixtures/site/resolved-North.json
```

## Open points

- `sha256` and `models_dirty` are computed from the git binary when available; in the container
  (no git) `models_dirty` is null and the commit is read from `.git` files.
