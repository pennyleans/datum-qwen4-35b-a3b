#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=build
if [[ ${1:-} == check ]]; then
    mkdir -p build
    SCALAR=0 ./build.sh test >build/vector.out
    SCALAR=1 ./build.sh test >build/scalar.out
    cmp build/vector.out build/scalar.out
    echo "PASS synthetic CPU replay, $(wc -l <build/vector.out) matching digests"
    exit 0
fi
src=main.cpp
target=glimmer_cpu
if [[ ${1:-} == test ]]; then
    out=build/test-${SCALAR:-0}
    src=test.cpp
    target=test_cpu
fi
mkdir -p "$out"
flags=(-O3 -fno-fast-math -ffp-contract=off)
if [[ ${SCALAR:-0} != 1 ]] && grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && grep -qw f16c /proc/cpuinfo; then
    flags+=(-mavx2 -mf16c -mfma)
fi
for unit in df_common df_trig; do
    "${CC:-cc}" -std=c17 "${flags[@]}" -c "../../../src/$unit.c" -o "$out/$unit.o"
done
"${CXX:-c++}" -std=c++17 -Wall -Wextra "${flags[@]}" -fopenmp "$src" "$out/df_common.o" "$out/df_trig.o" -l:libcrypto.so.3 -o "$out/$target"
if [[ $src == test.cpp ]]; then OMP_NUM_THREADS=2 "$out/$target"; fi
