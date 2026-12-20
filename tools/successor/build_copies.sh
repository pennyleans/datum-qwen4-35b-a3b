#!/bin/bash
# Isolate thread-block counts in the prefill transfer stream. Preserve PTX and decode.
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/cc.sh
out=$(realpath "$2")
mkdir -p "$out"
opts=(-DDF_EXPERT_TIER -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=64
      -DDF_TIER_HIT -DDF_TIER_COLS=8 -DDF_TIER_SPLIT -DDF_QSA_RADIX -DDF_QSA_COMPACT
      -DDF_QSA_JOINT -DDF_QSA_RIGHTSIZE=2)
common=(-std=c17 -O3 -ffp-contract=off -Isrc -I"$1" -fopenmp tools/successor/probe.c src/df_model.c
        src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c)
for size in 12 4 32 8 20;do
    mkdir "$out/c$size"
    cp src/df_card.c "$out/c$size/"
    sed "s/,12,1,1,256,/,$size,1,1,256,/g" src/df_tier_host.h > "$out/c$size/df_tier_host.h"
    test "$(grep -c "cu.launch(c->tier_.*,$size,1,1,256," "$out/c$size/df_tier_host.h")" = 2
    "$cc" "${common[@]}" -DDF_CUDA "${opts[@]}" "$out/c$size/df_card.c" -ldl -lm -o "$out/cp$size" &
    pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
printf '%s  %s\n' "$(awk '$2=="tier" {print $1}' tools/successor/receipts/live/joint.manifest)" "$out/cp12" | sha256sum -c -
