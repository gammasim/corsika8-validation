#!/usr/bin/env bash
# Build a CORSIKA7 validation image.
# Usage: build-corsika7.sh generic|avx2|dump   [JOBS=16]
#   generic, avx2: CORSIKA 7.8050 (509b9ffa), corsika7-config v1.0.0, opt patches v1.2.0 (avx2 only)
#   dump: corsika7 checkout commit 911998f6 (C7_REV) + patches/c7-cerenk-dump.patch, generic flags
# Output: $C8VAL_IMAGES/corsika7-<variant>-<rev>.sif
set -euo pipefail
variant=${1:?generic|avx2|dump}
here=$(cd "$(dirname "$0")" && pwd)
ws=${C8VAL_WORKSPACE:-$(cd "$here/../../.." && pwd)}
images=${C8VAL_IMAGES:-/lustre/fs24/group/cta/users/maierg/corsika8/images}
build=${C8VAL_BUILD:-/lustre/fs24/group/cta/users/maierg/corsika8/build}
optrepo=${C8VAL_OPT_PATCHES:-$ws/../../corsika-opt-patches}
notes=$ws/project-notes/projects/cta/202612/corsika8-cherenkov
case "$variant" in
  generic|avx2) c7rev=509b9ffaf1c1a2d88a4d9eeb298099e764d41b2a ;;
  dump) c7rev=$(git -C "$ws/corsika7" rev-parse --verify "${C7_REV:-911998f6}^{commit}") ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac
cfgrev=47e6d1f35310a9b32ba838f0c247609da2e619b3
optrev=8b516bc33f6a364d9e9dade34b183d551babc144
stage=$build/stage-c7-$variant
export APPTAINER_TMPDIR=${C8VAL_BUILD_TMP:-/tmp/$USER-apptainer} APPTAINER_CACHEDIR=$build/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$images"
rm -rf "$stage" && mkdir -p "$stage/src/corsika7"
git -C "$ws/corsika7" archive "$c7rev" | tar -x -C "$stage/src/corsika7"
git -C "$ws/corsika7-config" show "$cfgrev:config/78050/config_epos_urqmd_flat.h" > "$stage/src/config.h"
if [ "$variant" = avx2 ]; then
  git -C "$optrepo" archive "$optrev" build_opt | tar -x -C "$stage/src"
  cp -rL "$stage/src/build_opt/corsikaOptPatch-78050/." "$stage/src/corsika7/"
  rm -rf "$stage/src/build_opt"
fi
[ "$variant" = dump ] && cp "$notes/patches/c7-cerenk-dump.patch" "$stage/src/"
curl -sSfL -o "$stage/src/autoconf-2.71.tar.gz" https://ftp.gnu.org/gnu/autoconf/autoconf-2.71.tar.gz
echo "431075ad0bf529ef13cb41e9042c542381103e80015686222b8a9d4abef42a1c  $stage/src/autoconf-2.71.tar.gz" | sha256sum -c -
{ echo "corsika7_revision: \"$c7rev\""; echo "corsika7_config_revision: \"$cfgrev\"";
  [ "$variant" = avx2 ] && echo "corsika_opt_patch_revision: \"$optrev\""
  [ "$variant" = dump ] && echo "dump_patch_sha256: \"$(sha256sum "$stage/src/c7-cerenk-dump.patch" | cut -d' ' -f1)\""
  true; } > "$stage/src/revisions.txt"
out=$images/corsika7-$variant-${c7rev:0:8}.sif
apptainer build --fakeroot --force --build-arg STAGE="$stage" --build-arg VARIANT="$variant" \
  --build-arg JOBS="${JOBS:-16}" "$out" "$here/corsika7.def"
sha256sum "$out"
