#!/usr/bin/env bash
# Incremental CORSIKA8 development builds in the dev image, one per task.
#
#   c8-dev.sh build NAME WORKTREE [TARGET...]   sync WORKTREE into the build, compile TARGETs
#                                               (default: c8_air_shower testModules)
#   c8-dev.sh exec NAME COMMAND...              run COMMAND in the dev image with the build
#                                               bound at /workdir/corsika{,-build}; the current
#                                               directory is bound and used as working directory
#
# NAME selects $C8VAL_BUILD/dev-NAME/{src,build}; it is created from dev-template (a built
# tree of 202612-corsika8-cherenkov at ee434338) on first use. Only files whose content differs
# are copied (no timestamps), so make rebuilds only what changed. Jobs: C8_JOBS (default 10).
# Register the build for c8val runs with "dev_build": "$C8VAL_BUILD/dev-NAME" in an image entry
# of containers/images.json (code c8).
set -euo pipefail
build=${C8VAL_BUILD:-/lustre/fs24/group/cta/users/maierg/corsika8/build}
image=${C8_DEV_IMAGE:-${C8VAL_IMAGES:-/lustre/fs24/group/cta/users/maierg/corsika8/images}/corsika8-dev-347765a9.sif}
export APPTAINER_CACHEDIR=$build/cache
cmd=${1:?usage: c8-dev.sh build|exec NAME ...}
name=${2:?NAME missing}
dev=$build/dev-$name
shift 2
if [ ! -d "$dev" ]; then
  [ -d "$build/dev-template" ] || { echo "no $build/dev-template" >&2; exit 1; }
  echo "creating $dev from dev-template" >&2
  mkdir -p "$dev"
  cp -a "$build/dev-template/src" "$build/dev-template/build" "$dev/"
fi
run() {
  apptainer exec --cleanenv --bind "$dev/src:/workdir/corsika" --bind "$dev/build:/workdir/corsika-build" \
    --bind "$PWD" --pwd "$PWD" "$image" "$@"
}
case "$cmd" in
  build)
    wt=${1:?WORKTREE missing}
    shift
    [ $# -gt 0 ] || set -- c8_air_shower testModules
    rsync -rlpc --delete \
      --exclude .git --exclude .claude --exclude .agents --exclude .pi \
      --exclude modules/data --exclude modules/conex/cxroot --exclude conan_cmake \
      "$wt/" "$dev/src/"
    run bash -c "cd /workdir/corsika-build && cmake --build . --parallel ${C8_JOBS:-10} --target $* 2>&1 | grep -E 'error|Error|warning: unused|Built target' ; exit \${PIPESTATUS[0]}"
    ;;
  exec)
    run "$@"
    ;;
  *)
    echo "unknown command $cmd" >&2
    exit 2
    ;;
esac
