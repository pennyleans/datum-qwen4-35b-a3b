#!/bin/sh
# Experimental build for Linux CUDA. No installed runtime artifacts are replaced.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$1"
p=$(cd "$1" && pwd)
cd "$root"
t=tools/successor
inc=${CUDA_INCLUDE:-/usr/local/cuda/include}
lib=${CUDA_LIB:-/usr/lib/wsl/lib}
arch=${CUDA_ARCH:-sm_86}
python3 "$t/tile.py" "$p/table_tile.h"
clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch="$arch" -Isrc -I"$p" \
    -O2 -ffp-contract=off -fno-fast-math -S "$t/expert.cu" -o "$p/expert.ptx"
python3 tools/check_ptx.py "$p/expert.ptx"
for name in common math ref; do
    gcc -O3 -ffp-contract=off -Isrc -std=c17 -c "src/df_$name.c" -o "$p/$name.o"
done
g++ -std=c++17 -O3 -ffp-contract=off -march=native -Wall -Wextra -Isrc -I"$inc" "$t/expert.cpp" \
    "$p/common.o" "$p/math.o" "$p/ref.o" -L"$lib" -lcuda -lm -o "$p/expert"
cc -std=c17 -O3 -ffp-contract=off -Wall -Wextra -Isrc -DDF_CUDA -fopenmp "$t/capture.c" \
    src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c \
    src/df_card.c src/sha256.c -ldl -lm -o "$p/capture"
python3 "$t/routing.py" "$p/card-routing.c"
cc -std=c17 -O3 -ffp-contract=off -Wall -Wextra -Isrc -DDF_CUDA -fopenmp "$t/routing.c" \
    src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c \
    "$p/card-routing.c" src/sha256.c -ldl -lm -o "$p/routing"
