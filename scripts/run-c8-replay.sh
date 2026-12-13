#!/usr/bin/env bash
# Replay a segment table through the CORSIKA8 Cherenkov emitter (corsika8-gm test
# testCherenkovSegmentReplay, tag [.c8val-segments]) in the C8 dev image.
# Usage: scripts/run-c8-replay.sh SEGMENTS.csv OUT-emission.csv [ATMPROF]
# Build once (out of source, local disk): C8_REPLAY_BUILD (default /tmp/$USER-c8seg-build); the
# empty submodules of the checkout are replaced by the staged trees of the image build.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${C8VAL_WORKSPACE:-$(dirname "$repo")}
data=${C8VAL_DATA:-/lustre/fs24/group/cta/users/maierg/corsika8}
sif=${C8_DEV_IMAGE:-$data/images/corsika8-dev-347765a9.sif}
stage=${C8_STAGE:-$data/build/stage-c8-347765a9/corsika8}
build=${C8_REPLAY_BUILD:-/tmp/$USER-c8seg-build}
seg=$(realpath "$1"); out=$(realpath -m "$2"); atm=${3:+$(realpath "$3")}
mkdir -p "$build" "$(dirname "$out")"
run() {
  apptainer exec --cleanenv --bind "$ws/corsika8-gm:/src" --bind "$stage/modules/data:/src/modules/data" \
    --bind "$stage/modules/conex/cxroot:/src/modules/conex/cxroot" --bind "$build:/build" \
    --bind "$(dirname "$seg")" --bind "$(dirname "$out")" ${atm:+--bind "$(dirname "$atm")"} --pwd /build \
    --env C8VAL_SEGMENTS="$seg" --env C8VAL_EMISSION_OUT="$out" ${atm:+--env C8VAL_ATMPROF="$atm"} \
    --env C8VAL_C8_REVISION="$(git -C "$ws/corsika8-gm" rev-parse --short HEAD)$(git -C "$ws/corsika8-gm" diff --quiet || echo +dirty)" \
    "$sif" bash -c "$1"
}
if [ ! -x "$build/tests/modules/testModules" ]; then
  # Expand PATH inside the container, not in the host shell.
  # shellcheck disable=SC2016
  run 'export PATH=/opt/venv/bin:$PATH CONAN_HOME=/opt/conan2
       cmake -S /src -B /build -D CONAN_CMAKE_DIR=/workdir/corsika/conan_cmake \
         -D CMAKE_TOOLCHAIN_FILE=/workdir/corsika/conan_cmake/conan_toolchain.cmake \
         -D CMAKE_POLICY_DEFAULT_CMP0091=NEW -D CMAKE_BUILD_TYPE=Release -D WITH_FLUKA=OFF &&
       cmake --build /build --target testModules -j 32'
fi
run './tests/modules/testModules "[.c8val-segments]"'
