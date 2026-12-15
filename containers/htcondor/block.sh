#!/usr/bin/env bash
# One HTCondor job: one seed block of one code.
# Arguments: CASE CODE BLOCK REVISION. Environment (from block.sub): C8VAL_REPO, C8VAL_WORKSPACE,
# C8VAL_IMAGES, C8VAL_RAW, C8VAL_TABLES, C8VAL_PROPOSAL.
#
# No nested apptainer: the analysis image runs the two Python stages (prepare, finish) and the
# code image is started by this shell on the job host, from the argument list that prepare
# wrote to apptainer.nul. The code run is timed with the bash time keyword (child rusage).
set -euo pipefail
case_id=$1
code=$2
block=$3
revision=$4
: "${C8VAL_REPO:?}" "${C8VAL_WORKSPACE:?}" "${C8VAL_IMAGES:?}" "${C8VAL_RAW:?}" "${C8VAL_TABLES:?}" "${C8VAL_PROPOSAL:?}"

analysis=(apptainer exec --cleanenv
  --bind "$C8VAL_REPO:$C8VAL_REPO:ro" --bind "$C8VAL_WORKSPACE:$C8VAL_WORKSPACE:ro"
  --bind "$C8VAL_IMAGES:$C8VAL_IMAGES:ro" --bind "$C8VAL_RAW:$C8VAL_RAW"
  --bind "$C8VAL_TABLES:$C8VAL_TABLES:ro" --bind "$C8VAL_PROPOSAL:$C8VAL_PROPOSAL"
  --env "PYTHONPATH=$C8VAL_REPO/src" --env "C8VAL_RAW=$C8VAL_RAW" --env "C8VAL_IMAGES=$C8VAL_IMAGES"
  --env "C8VAL_WORKSPACE=$C8VAL_WORKSPACE" --env "C8VAL_TABLES=$C8VAL_TABLES"
  --env "C8VAL_PROPOSAL=$C8VAL_PROPOSAL" --pwd "$C8VAL_REPO"
  "$C8VAL_IMAGES/analysis.sif")
c8val=(python -m corsika8_validation execute --case "$case_id" --code "$code" --block "$block" --revision "$revision")

# the block directory is created by prepare (same layout as execute.block_dir)
bd=$("${analysis[@]}" "${c8val[@]}" --stage prepare | tail -n 1)
mapfile -d '' -t code_args < "$bd/apptainer.nul"

TIMEFORMAT='%R %U %S'
rc=0
{ time apptainer "${code_args[@]}" >> "$bd/run.log" 2>&1 ; } 2> "$bd/timing.txt" || rc=$?

"${analysis[@]}" "${c8val[@]}" --stage finish --exit-code "$rc" --timing "$bd/timing.txt"
exit "$rc"
