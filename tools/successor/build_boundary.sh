#!/bin/bash
# Untimed probes. Rebuild the plain hosts alongside them to check the flags.
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/cc.sh
mkdir -p "$2"
opts=(-DDF_EXPERT_TIER -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=64
      -DDF_TIER_HIT -DDF_TIER_COLS=8 -DDF_TIER_SPLIT -DDF_QSA_RADIX -DDF_QSA_COMPACT
      -DDF_QSA_JOINT -DDF_QSA_RIGHTSIZE=2)
common=(-std=c17 -O3 -ffp-contract=off -Isrc -I"$1" -fopenmp tools/successor/probe.c src/df_model.c
        src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c)
for mode in plain trace; do
    flag=()
    if [[ "$mode" == trace ]]; then flag=(-DDF_LIVE_TRACE); fi
    "$cc" "${common[@]}" "${flag[@]}" -DDF_CUDA "${opts[@]}" src/df_card.c -ldl -lm -o "$2/$mode-tier"
    "$cc" "${common[@]}" "${flag[@]}" -DDF_AVX2 -mavx2 -mfma src/df_avx2.c -lm -o "$2/$mode-cpu"
done
for pair in cpu:cpu.sha tier:joint.manifest; do
    name=${pair%:*}
    hash=$(awk -v n="$name" '$2==n {print $1}' "tools/successor/receipts/live/${pair#*:}")
    printf '%s  %s\n' "$hash" "$2/plain-$name" | sha256sum -c -
done
