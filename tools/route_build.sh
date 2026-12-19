#!/bin/sh
# Research builds for the routed-expert probes: OUT/m3 (with --experts) and OUT/route_probe, on the card
# (CUDA through the committed PTX) with this machine's CPU kernels. Not law runs.
# usage: sh tools/route_build.sh OUT
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: sh tools/route_build.sh OUT}
mkdir -p "$out"
. "$here/tools/cc.sh"
pick_backend
s=$here/src
common="$s/df_card.c $s/df_model.c $s/df_gguf.c $s/df_math.c $s/df_trig.c $s/df_common.c $s/df_ref.c $s/sha256.c"
[ "$be" = ref ] || common="$common $extra"
f="-std=c17 -O2 -ffp-contract=off -D_GNU_SOURCE -DDF_CUDA $fl $omp -I$s"
$cc $f "$s/m3.c" $common -ldl -lm -o "$out/m3"
$cc $f "$s/route_probe.c" $common -ldl -lm -o "$out/route_probe"
echo "built $out/m3 and $out/route_probe ($be)"
