#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here"
mkdir -p "$1"
out=$(cd "$1" && pwd)
. tools/cc.sh
build_tok
set -- -std=c17 -O3 -ffp-contract=off -Wall -Wextra -Isrc tools/successor/probe.c src/df_model.c \
  src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c
case "$(uname -sm)" in
 'Linux x86_64')
    "$cc" "$@" -DDF_CUDA -fopenmp src/df_card.c -ldl -lm -o "$out/gpu"
    "$cc" "$@" -DDF_AVX2 -mavx2 -mfma -fopenmp src/df_avx2.c -lm -o "$out/cpu" ;;
 'Darwin arm64')
    "$cc" "$@" -DDF_METAL src/df_metal.m -fobjc-arc -framework Foundation -framework Metal -lm -o "$out/gpu" ;;
 *) echo "Expected Linux x86-64 or Apple silicon" >&2; exit 2 ;;
esac
