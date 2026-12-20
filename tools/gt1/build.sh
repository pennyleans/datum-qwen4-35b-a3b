#!/bin/sh
# Build the two backends explicitly even if the build host has no GPU.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here"
dest=${1:?give an output directory outside this tree}
mkdir -p "$dest/libexec"
out=$(cd "$dest/libexec" && pwd)
. ./tools/cc.sh
pick_backend
if [ "$(uname -s)" = Darwin ]; then export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0}; fi
case "$(uname -sm)" in
 'Linux x86_64') test "$be" = avx2; gpu=cuda;cp ptx/df_fwd.ptx ptx/df_fwd80.ptx ptx/df_vis.ptx "$out/" ;;
 'Darwin arm64') test "$be" = neon; gpu=metal;cp src/df_metal.metal "$out/" ;;
 *) echo "Expected x86-64 Linux or arm64 macOS" >&2;exit 1;;
esac
base="-std=c17 -ffp-contract=off -O2 -Isrc"
fwd="src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c"
card_be=
build_datum
$cc $base $fl $omp src/m2.c $fwd "$extra" -lm -o "$out/m2"
card_be=$gpu
build_datum
if [ "$gpu" = cuda ];then set -- -DDF_CUDA src/df_card.c -ldl
else set -- -DDF_METAL src/df_metal.m -fobjc-arc -framework Foundation -framework Metal;fi
$cc $base $fl $omp src/m3.c $fwd "$extra" "$@" -lm -o "$out/m3"
cp fixtures/p1.ids fixtures/model.ids "$out/"
case "$gpu" in cuda) sh tools/gt1/bundle-kv8.sh "$out";; esac
cp LICENSE NOTICE THIRD-PARTY.md DIGESTS "$out/.."
rm -f "$out/omp" "$out/omp.c" "$out/mtl" "$out/mtl.m"
install -m 755 tools/gt1/launch.sh "$out/../datum"
