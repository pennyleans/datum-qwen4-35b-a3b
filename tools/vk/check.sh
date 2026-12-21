#!/bin/sh
# Standalone arithmetic gate. No model or installed Datum executable required.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work"/*; rmdir "$work"' EXIT
cc=${CC:-cc}
"$cc" -O2 -std=c17 -ffp-contract=off -Isrc src/df_common.c src/df_ref.c src/sha256.c \
    tools/vk/arithmetic.c -lvulkan -lm -o "$work/arith"
build() {
    variant=$1
    source=$2
    shift 2
    glslangValidator -V --target-env vulkan1.2 -Isrc/vk "$@" "$source" -o "$work/base.spv"
    spirv-dis "$work/base.spv" -o "$work/base.asm"
    python3 tools/vk/strict.py < "$work/base.asm" > "$work/strict.asm"
    spirv-as --target-env vulkan1.2 "$work/strict.asm" -o "$work/$variant.spv"
    spirv-val --target-env vulkan1.2 "$work/$variant.spv"
}
expect_failure() {
    code=$1
    pattern=$2
    shift 2
    actual=0
    "$work/arith" "$@" > "$work/reject" 2>&1 || actual=$?
    if [ "$actual" -ne "$code" ] || ! grep -Eq "$pattern" "$work/reject"; then
        cat "$work/reject" >&2
        echo "expected exit $code and $pattern" >&2
        exit 1
    fi
    grep -Em1 "$pattern" "$work/reject"
    echo "PASS: caught $pattern (exit $code)"
}
shader=src/vk/arithmetic.comp
build guarded "$shader"
"$work/arith" "$work/guarded.spv" > "$work/results" || { cat "$work/results"; exit 1; }
cat "$work/results"
for k in gt1_exact gt2_exact; do
    pin=$(awk -v k="$k" '$1==k {print $2}' DIGESTS)
    got=$(awk -v k="$k" '$1==k {print $2}' "$work/results")
    [ -n "$pin" ] && [ "$pin" = "$got" ] || { echo "FAIL: $k pin" >&2; exit 1; }
done
expect_failure 2 'missing shaderFmaFloat32' "$work/guarded.spv" --mask-fma

# Change the shader itself, leaving the CPU oracle and input data alone.
sed 's/y\[5\*i+2\] = fma32(a, b, c);/y[5*i+2] = add32(mul32(a, b), c);/' "$shader" > "$work/split.comp"
build split "$work/split.comp"
expect_failure 1 '^fma\[' "$work/split.spv"
sed 's/w += 3 \* trit/w += 2 * trit/' "$shader" > "$work/weight.comp"
build weight "$work/weight.comp"
expect_failure 1 '^GT2\[' "$work/weight.spv"
echo 'PASS: guarded Vulkan arithmetic and GT projections'
if [ "${NATIVE_PROBE:-0}" = 1 ]; then
    echo 'Diagnostic only: native operations without denormal guards'
    build native "$shader" -DNATIVE_PROBE
    "$work/arith" "$work/native.spv"
fi
