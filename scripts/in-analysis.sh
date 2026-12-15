#!/usr/bin/env bash
# Run a command in the analysis image with the workspace and the data area bound.
# Usage: scripts/in-analysis.sh COMMAND...   (e.g. python -m corsika8_validation run --suite suites/smoke.json --out results/smoke)
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${C8VAL_WORKSPACE:-$(dirname "$repo")}
images=${C8VAL_IMAGES:-/lustre/fs24/group/cta/users/maierg/corsika8/images}
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
exec apptainer exec --cleanenv --bind "$ws" --bind "$data" --pwd "$PWD" \
  --env PYTHONPATH="$repo/src" --env C8VAL_WORKSPACE="$ws" --env C8VAL_IMAGES="$images" \
  --env C8VAL_RAW="${C8VAL_RAW:-$data/raw}" --env C8VAL_FIXTURES="${C8VAL_FIXTURES:-$data/fixtures}" \
  "$images/analysis.sif" "$@"
