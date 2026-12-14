#!/usr/bin/env bash
# Run a command in the obdeect image with the obdeect venv (obdeect-stream, obdeect-ray-tracing,
# obdeect-camera) on the PATH. Usage: scripts/in-obdeect.sh COMMAND...   (e.g. obdeect stream --help)
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${C8VAL_WORKSPACE:-$(dirname "$repo")}
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
images=${C8VAL_IMAGES:-$data/images}
venv=${C8VAL_OBDEECT_VENV:-$data/venv-obdeect}
exec apptainer exec --cleanenv --bind "$ws" --bind "$data" --pwd "$PWD" \
  --env PATH="$venv/bin:/usr/local/bin:/usr/bin:/bin" --env PYTHONPATH="$repo/src" "$images/obdeect-py314.sif" "$@"
