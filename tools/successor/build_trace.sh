#!/bin/sh
# Compile the two full-logit probes. Use the same PTX files as the speed runs.
set -eu
cd "$(dirname "$0")/../.."
. tools/cc.sh
out=$1
test -s "$out/tier_layout.h"
for name in base tier; do
    opts=
    if [ "$name" = tier ]; then opts="-DDF_EXPERT_TIER -DDF_TIER_PIPE -DDF_TIER_STEP"; fi
    "$cc" -std=c17 -O3 -ffp-contract=off -Isrc -I"$out" -DDF_LIVE_TRACE -DDF_CUDA $opts -fopenmp \
        tools/successor/probe.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c \
        src/df_ref.c src/sha256.c src/df_card.c -ldl -lm -o "$out/trace-$name"
done
