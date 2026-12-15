#!/usr/bin/env bash
# Run seed blocks locally (same job script as HTCondor), several in parallel.
# Usage: scripts/run-blocks.sh CASE REVISION "CODES" FIRST_BLOCK LAST_BLOCK [PARALLEL]
#   e.g. scripts/run-blocks.sh cases/reference/smoke-g100-z20.json c8-347765a9 "c7 c8" 0 0
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
export C8VAL_REPO=$repo
export C8VAL_WORKSPACE=${C8VAL_WORKSPACE:-$(dirname "$repo")}
export C8VAL_IMAGES=${C8VAL_IMAGES:-$data/images}
export C8VAL_RAW=${C8VAL_RAW:-$data/raw}
export C8VAL_TABLES=${C8VAL_TABLES:-$C8VAL_WORKSPACE/../../corsika7-interaction-tables/interaction-tables}
C8VAL_TABLES=$(cd "$C8VAL_TABLES" && pwd)
export C8VAL_TABLES
export C8VAL_PROPOSAL=${C8VAL_PROPOSAL:-$data/proposal-tables}
mkdir -p "$C8VAL_RAW" "$C8VAL_PROPOSAL"
case_arg=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
rev=$2; codes=$3; first=$4; last=$5; par=${6:-4}
mkdir -p "$C8VAL_RAW/$rev/joblogs"
# shellcheck disable=SC2016
for code in $codes; do for b in $(seq "$first" "$last"); do echo "$code $b"; done; done |
  xargs -P "$par" -L 1 bash -c 'bash "$C8VAL_REPO/containers/htcondor/block.sh" "$0" "$2" "$3" "$1" >> "$C8VAL_RAW/$1/joblogs/$(basename "$0" .json)-$2-$3.log" 2>&1 && echo "done $2 block $3" || echo "FAILED $2 block $3 rc=$?"' "$case_arg" "$rev"
