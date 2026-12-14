#!/usr/bin/env bash
# Dump atmosphere, refraction and slant-depth tables from the C8 atmosphere of an atmprof
# table (corsika8-gm test AtmosphereTables, tag [.c8val-atmosphere]) in the C8 dev image.
# Usage: scripts/run-c8-atmosphere.sh ATMPROF OUT-DIR [OBSLEV_M]
# Env: C8_ATM_BUILD (default /tmp/$USER-c8-atm-build), C8VAL_STEP_M (nh.csv step, default 1).
# The build directory is out of source on local disk; the empty submodules of the checkout
# are replaced by the staged trees of the image build.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${C8VAL_WORKSPACE:-$(dirname "$repo")}
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
sif=${C8_DEV_IMAGE:-$data/images/corsika8-dev-347765a9.sif}
stage=${C8_STAGE:-$data/build/stage-c8-347765a9/corsika8}
build=${C8_ATM_BUILD:-/tmp/$USER-c8-atm-build}
atm=$(realpath "$1"); out=$(realpath -m "$2"); obs=${3:-2156}
mkdir -p "$build" "$out"
run() {
  apptainer exec --cleanenv --bind "$ws/corsika8-gm:/src" --bind "$stage/modules/data:/src/modules/data" \
    --bind "$stage/modules/conex/cxroot:/src/modules/conex/cxroot" --bind "$build:/build" \
    --bind "$(dirname "$atm")" --bind "$out" --pwd /build \
    --env C8VAL_ATMPROF="$atm" --env C8VAL_OUT="$out" --env C8VAL_OBSLEV_M="$obs" \
    --env C8VAL_STEP_M="${C8VAL_STEP_M:-1}" \
    "$sif" bash -c "$1"
}
# Configure once; the build step runs every time (incremental) so source edits take effect.
if [ ! -f "$build/CMakeCache.txt" ]; then
  # Expand PATH inside the container, not in the host shell.
  # shellcheck disable=SC2016
  run 'export PATH=/opt/venv/bin:$PATH CONAN_HOME=/opt/conan2
       cmake -S /src -B /build -D CONAN_CMAKE_DIR=/workdir/corsika/conan_cmake \
         -D CMAKE_TOOLCHAIN_FILE=/workdir/corsika/conan_cmake/conan_toolchain.cmake \
         -D CMAKE_POLICY_DEFAULT_CMP0091=NEW -D CMAKE_BUILD_TYPE=Release -D WITH_FLUKA=OFF'
fi
# shellcheck disable=SC2016
run 'export PATH=/opt/venv/bin:$PATH CONAN_HOME=/opt/conan2
     cmake --build /build --target testModules -j 20'
run './tests/modules/testModules "[.c8val-atmosphere]"'
