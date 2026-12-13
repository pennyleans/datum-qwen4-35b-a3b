#!/bin/sh
# Run the PTX kernels on this machine's NVIDIA card and compare with the scalar reference.
# Needs a C compiler and the NVIDIA driver library. No CUDA toolkit.
# usage: sh run_cuda.sh [OUT] [exp]     (exp also runs exp over all 2^32 inputs on the card)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/datum-m1}
mkdir -p "$out"
cc=${CC:-gcc}
fl="-std=c17 -ffp-contract=off -Wall -Wextra -O2 -DDF_CUDA -I$here/src"
lib="$here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c $here/src/df_cuda.c"
ptx="$here/ptx/df_kern.ptx"
if command -v python3 >/dev/null 2>&1; then
    r=$(python3 "$here/tools/check_ptx.py" "$ptx") || { echo "$r"; echo "FAIL: the PTX breaks the law (tools/check_ptx.py)"; exit 1; }
    echo "$r" | tail -1
fi
$cc $fl $lib "$here/src/m1.c" -ldl -lm -o "$out/m1-cuda"
"$out/m1-cuda" "$here/fixtures" ref | sed 1d > "$out/ref.txt"
"$out/m1-cuda" "$here/fixtures" cuda --ptx "$ptx" > "$out/cuda.txt"
head -1 "$out/cuda.txt"
[ "$(wc -l < "$out/ref.txt")" -eq 11 ] || { cat "$out/ref.txt"; echo "FAIL: the scalar reference did not print 11 kernel digests"; exit 1; }
if sed 1d "$out/cuda.txt" | diff "$out/ref.txt" - > "$out/cuda.diff"; then
    echo "PASS: card digests equal the scalar reference, $(wc -l < "$out/ref.txt") kernels"
else
    cat "$out/cuda.diff"; echo "FAIL: card digests differ from the scalar reference"; exit 1
fi
"$out/m1-cuda" "$here/fixtures" cuda --ptx "$ptx" --time | sed 1d
if [ "${2:-}" = exp ]; then
    $cc $fl $lib "$here/src/exp_all.c" -ldl -lm -o "$out/exp_all-cuda"
    "$out/exp_all-cuda" "$ptx"
fi
