#!/usr/bin/env bash
# Build the CORSIKA8 validation image from the local corsika8-gm checkout at a pinned commit.
# Usage: [C8_REV=347765a9] [C8_WORKTREE=0] [JOBS=32] [KEEP_BUILD=0] build-corsika8.sh
#   C8_WORKTREE=1 stages the uncommitted working tree instead of the commit (image label <rev>-wt<diffhash>).
# Output: $C8VAL_IMAGES/corsika8-<rev>.sif (KEEP_BUILD=1: corsika8-dev-<rev>.sif with build tree, module tests and Conan deps). Staging and caches under $C8VAL_BUILD.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=${C8VAL_WORKSPACE:-$(cd "$here/../../.." && pwd)}
images=${C8VAL_IMAGES:-/lustre/fs24/group/cta/users/maierg/corsika8/images}
build=${C8VAL_BUILD:-/lustre/fs24/group/cta/users/maierg/corsika8/build}
repo=$ws/corsika8-gm
rev=$(git -C "$repo" rev-parse --verify "${C8_REV:-347765a9}^{commit}")
short=${rev:0:8}
stage=$build/stage-c8-$short
export APPTAINER_TMPDIR=${C8VAL_BUILD_TMP:-/tmp/$USER-apptainer} APPTAINER_CACHEDIR=$build/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$images"
if [ "${C8_WORKTREE:-0}" = 1 ]; then
  # uncommitted working tree on top of $rev: label <rev8>-wt<sha256 of the diff, 8>
  wt=$(cd "$repo" && { git diff "$rev"; git ls-files --others --exclude-standard | sort | xargs -r cat; } | sha256sum | cut -c1-8)
  short=${rev:0:8}-wt$wt
  stage=$build/stage-c8-$short
  rm -rf "$stage" && mkdir -p "$stage/corsika8"
  rsync -a --exclude .git --exclude .claude --exclude .agents --exclude .pi --exclude modules/data --exclude modules/conex/cxroot "$repo/" "$stage/corsika8/"
  echo "$rev+worktree-$wt" > "$stage/corsika_revision"
  (cd "$repo" && git diff "$rev" > "$stage/worktree.diff")
else
  rm -rf "$stage" && mkdir -p "$stage/corsika8"
  git -C "$repo" archive "$rev" | tar -x -C "$stage/corsika8"
  echo "$rev" > "$stage/corsika_revision"
fi
# submodules at the revisions recorded in the commit
git -C "$repo" ls-tree "$rev" modules/data modules/conex/cxroot | while read -r _ type sub path; do
  [ "$type" = commit ] || continue
  case "$path" in
    modules/data) url=https://gitlab.kit.edu/kit/airshowerphysics/corsika-data.git ;;
    modules/conex/cxroot) url=https://gitlab.kit.edu/kit/airshowerphysics/cxroot.git ;;
  esac
  rm -rf "${stage:?}/corsika8/$path"
  git init -q "$stage/corsika8/$path"
  git -C "$stage/corsika8/$path" fetch -q --depth 1 "$url" "$sub"
  git -C "$stage/corsika8/$path" checkout -q FETCH_HEAD
  git -C "$stage/corsika8/$path" lfs pull 2>/dev/null || true
  rm -rf "$stage/corsika8/$path/.git"
done
suffix=; [ "${KEEP_BUILD:-0}" = 1 ] && suffix=-dev
out=$images/corsika8$suffix-$short.sif
apptainer build --fakeroot --force \
  --build-arg STAGE="$stage" --build-arg JOBS="${JOBS:-32}" \
  --build-arg BRANCH=202612-corsika8-cherenkov --build-arg KEEP_BUILD="${KEEP_BUILD:-0}" \
  "$out" "$here/corsika8.def"
sha256sum "$out"
