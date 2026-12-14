#!/usr/bin/env bash
# Muon impact-centred bins, ring radius/width and FIXCHI anchor for the bending and fixed-start muon cases.
# Usage (from the validation worktree): bash scripts/run-muonbins.sh [OUT_DIR]
set -euo pipefail
OUT="${1:-/lustre/fs24/group/cta/users/maierg/corsika8/results/muonbins}"
REV=c8-347765a9-wt7e6a6f84
RAW=/lustre/fs24/group/cta/users/maierg/corsika8/raw
mkdir -p "$OUT"
cases=()
for f in cases/bending/mu[+-]{8,20,100}-*.json cases/shower/north-z20-mu{8,20,100}-fixed.json; do
  [ -f "$f" ] && cases+=("$f")
done
for f in "${cases[@]}"; do
  name=$(basename "$f" .json)
  kind=$(basename "$(dirname "$f")")
  rc=0
  bash scripts/in-analysis.sh python -m corsika8_validation.muon_rings --case "$f" --revision "$REV" \
    --out "$OUT/$kind.$name.json" --raw "$RAW" > "$OUT/$kind.$name.log" 2>&1 || rc=$?
  echo "$kind.$name exit=$rc"
done
