#!/usr/bin/env bash
# Regenerate a C7 Cherenkov track/bunch dump with the instrumented image (corsika7-dump-<rev>.sif).
# Usage: scripts/run-c7-dump.sh CARD NAME [STRIDE] [MAX_TRACKS]
#   CARD: a level-1 card (project-notes .../inputs/c7-level1-*.inp); table paths are rewritten to /tables/.
# Output: $C8VAL_DATA/fixtures/c7dump/NAME.cerdump.txt plus the run directory NAME/ (log, IACT file).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
ws=${C8VAL_WORKSPACE:-$(dirname "$repo")}
tables=$(cd "${C8VAL_TABLES:-$ws/../../corsika7-interaction-tables/interaction-tables}" && pwd)
image=${C7_DUMP_IMAGE:-$data/images/corsika7-dump-911998f6.sif}
card=$1; name=$2; stride=${3:-1}; maxtrk=${4:-100000}
run=$data/fixtures/c7dump/$name
rm -rf "$run" && mkdir -p "$run"
sed -e 's|/run/tables/|/tables/|g' -e "s|^TELFIL .*|TELFIL $name.iact|" "$card" > "$run/$name.inp"
cp "$ws/corsika7/bernlohr/atmprof1.dat" "$run/"
apptainer exec --cleanenv --bind "$run" --bind "$tables:/tables:ro" --pwd "$run" \
  --env CERDUMP_FILE="$run/$name.cerdump.txt" --env CERDUMP_STRIDE="$stride" --env CERDUMP_MAX="$maxtrk" \
  "$image" bash -c "/opt/corsika7/bin/corsika < $name.inp > $name.log 2>&1"
ln -sfn "$name/$name.cerdump.txt" "$data/fixtures/c7dump/$name.cerdump.txt"
sha256sum "$run/$name.cerdump.txt" "$image"
tail -n 2 "$run/$name.log"
