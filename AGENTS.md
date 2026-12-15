# Repository Guidelines

## Project Structure

This repository validates CORSIKA8 Cherenkov light against CORSIKA7. Python code lives in `src/corsika8_validation/`. Start with `cli.py` for command dispatch, `cases.py` for configuration validation, `runner.py` for case execution, and `gates.py` for acceptance decisions. See [docs/design.md](docs/design.md) for the configuration and results contracts.

Put case definitions in `cases/<group>/<case>.json` and ordered case lists in `suites/<suite>.json`. Resolve case paths relative to the suite file. Keep small reference inputs in `fixtures/` and large simulation inputs outside Git. Container definitions and image metadata live in `containers/`.

## Build and Development Commands

Run these commands from the repository root.

- `python -m pip install -e '.[dev]'` installs the package and pytest in a Python 3.12+ development environment.
- `bash scripts/in-analysis.sh python -m pytest` runs the unit suite in the Apptainer analysis image. Set `C8VAL_IMAGES` and `C8VAL_DATA` if your image and data paths differ from the script defaults.
- `c8val run --suite suites/smoke.json --out results/smoke` runs the smoke suite with its required images and inputs. Use `--case cases/reference/smoke-g100-z20.json` in place of `--suite suites/smoke.json` to run a single case.
- `c8val report results/smoke --out smoke.md` renders the results as Markdown. Use `python -m corsika8_validation` wherever you would use `c8val`.

## Coding Style and Testing

Use four spaces for Python indentation, `snake_case` for modules and functions, and uppercase names for constants. Follow existing type annotations and preserve unit suffixes such as `energy_gev` in configuration fields.

Name pytest modules `test_<module>.py` and functions `test_<behavior>`. Keep unit tests deterministic and use synthetic inputs. To focus on one module, pass its path to pytest, for example `tests/test_gates.py`. Add regression coverage when changing gate decisions, input parsing, or output contracts.

## Commits and Pull Requests

Git history uses short subjects. Make new subjects specific to the change. In the pull request, summarize the behavior change, list the tests or validation cases run, and link any related issue. For changes to validation criteria or outputs, identify the affected cases and include representative results.
