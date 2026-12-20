#!/bin/bash
# Build in a new directory. No compiler needed on the GPU host.
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=$PWD/tools/successor
pins=$src/receipts/live
study=$(realpath "$1")
out=$(realpath -m "$2")
joint=$study/paired-joint/run
layout=$study/radix/joint-final
mkdir "$out"
mkdir -p "$out"/{build,cpconfirm/{ptx,ptx8}}
pack=$out/cpconfirm
export TMPDIR=$out/build
check() { printf '%s  %s\n' "$1" "$2" | sha256sum --check; }
check ccd25a4708c4044736d0aa9f03cd5d329b0340f80e8f1456a4be795ae97dc4e8 "$joint/manifest"
check 6f5d0fa185b17096de9bade6dd8832704741b8462b6ac13b83b8be85f5603bb3 "$pins/copies.manifest"
check c24d1a83f054958f018f3d6fc98b4dab3064c25aff9099da825957bdbfb75880 "$layout/tier_layout.h"
(cd "$joint" && sha256sum -c manifest)
cp "$joint"/{base,base.sha,table.sha,w65536.ids,execute} "$pack/"
for dir in ptx ptx8; do
    cp "$joint/$dir"/df_fwd{,80}.ptx "$pack/$dir/"
done
cp "$pins/4060/results/base0.jsonl" "$pack/reference.jsonl"
# Keep the exact flags and host edits used in build_copies.sh. Compile sequentially.
. tools/cc.sh
opts=(-DDF_EXPERT_TIER -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=64
      -DDF_TIER_HIT -DDF_TIER_COLS=8 -DDF_TIER_SPLIT -DDF_QSA_RADIX -DDF_QSA_COMPACT
      -DDF_QSA_JOINT -DDF_QSA_RIGHTSIZE=2)
common=(-std=c17 -O3 -ffp-contract=off -Isrc -I"$layout" -fopenmp tools/successor/probe.c src/df_model.c
        src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c)
"$cc" --version | head -1
test "$(grep -c ',12,1,1,256,' src/df_tier_host.h)" = 2
for n in 12 4 1 2 3 5 6; do
    d=$out/build/c$n
    mkdir "$d"
    cp src/df_card.c "$d/"
    sed "s/,12,1,1,256,/,$n,1,1,256,/g" src/df_tier_host.h > "$d/df_tier_host.h"
    test "$(grep -Ec "cu.launch\(c->tier_(pair|down),$n,1,1,256," "$d/df_tier_host.h")" = 2
    "$cc" "${common[@]}" -DDF_CUDA "${opts[@]}" "$d/df_card.c" -ldl -lm -o "$pack/cp$n"
    if [[ "$n" == 12 || "$n" == 4 ]]; then
        check "$(awk -v k="cp$n" '$2==k{print $1}' "$pins/copies.manifest")" "$pack/cp$n"
    fi
done
cmp "$pack/cp12" "$joint/tier"
cp "$src/cpconfirm"/{run,review.py} "$pack/"
(
    cd "$pack"
    grep -E '  (reference.jsonl|execute|ptx/df_fwd(80)?.ptx|w65536.ids)$' "$pins/copies.manifest" | sha256sum -c -
    sha256sum base base.sha table.sha execute run review.py reference.jsonl w65536.ids cp{1,2,3,4,5,6,12} ptx{,8}/* > manifest
    sha256sum --check manifest
)
cd "$out"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -cf - cpconfirm | gzip -n > cpconfirm.tgz
sha256sum cpconfirm.tgz cpconfirm/manifest > SHA256SUMS
sha256sum -c SHA256SUMS
