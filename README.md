# corsika8-validation

Validation of CORSIKA8 Cherenkov light against CORSIKA7.

## Layout

- `cases/<group>/<case>.json`: one test with its gates.
- `suites/<suite>.json`: ordered list of case files (paths relative to the suite file).
- `src/corsika8_validation/`: `cases` (load and validate), `gates` (decision rule, bootstrap), `runner` (requirements, commands, metrics, results), `report` (Markdown), `cli` (`c8val`).
- `tests/`: pytest unit tests with synthetic data only.
- `containers/`, `fixtures/`: images and inputs; large inputs stay outside Git (see `fixtures/inputs.json`).

## Run

Unit tests (in the analysis image, not on the host):

    apptainer exec --cleanenv --bind $PWD --pwd $PWD $C8VAL_IMAGES/analysis.sif python -m pytest

A suite or one case, then a report:

    c8val run --suite suites/<suite>.json --out <results-dir>
    c8val run --case cases/<group>/<case>.json --out <results-dir>
    c8val report <results-dir> --out <report>.md

Other subcommands (`summarize`, `compare`, `segments`, `inputs`, `cards`, `execute`, `submit`, `merge`) dispatch to their modules; `python -m corsika8_validation` is equivalent to `c8val`.

## Status codes

| Status | Exit | Meaning |
|---|---|---|
| PASS | 0 | interval inside tolerance |
| FAIL | 1 | interval disjoint from tolerance |
| ERROR | 2 | execution or configuration problem |
| BLOCKED | 3 | missing image, fixture or prerequisite |
| INCONCLUSIVE | 4 | interval straddles a tolerance edge; run more showers |
| RECORDED | 0 | report-only case; validates nothing |

A suite takes the worst case status in the order FAIL > ERROR > BLOCKED > INCONCLUSIVE > PASS > RECORDED.

## Results

`<results-dir>/summary.json` lists the cases and their statuses. Each case writes `<case_id>/result.json`, `<case_id>/metrics.json` (written by the case commands) and `<case_id>/logs/<command>.log`. The report lists unresolved cases first.

## Changelog

For each pull request, add a release note in `docs/changes/` named
`<PR number>.<feature|bugfix|maintenance>.md`. Additional fragments can use
a numeric suffix, such as `123.feature.1.md`. Use `towncrier build --draft --version VERSION`
to preview release notes and `towncrier build --version VERSION` to prepare a release.
