#!/bin/sh
# Compare mixed CPU/Vulkan forward passes with the corpus pins.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work"/*; rmdir "$work"' EXIT
pin() { awk -v name="$1" '$1 == name {print $2}' DIGESTS; }
require_file() {
    expected=$(pin "$1")
    sum=$(sha256sum "$2")
    [ -n "$expected" ] && [ "${sum%% *}" = "$expected" ] || { echo "wrong $1" >&2; exit 1; }
}
case $# in
    0) ;;
    2) require_file gt_model_file "$1"; require_file gt_table_file "$2" ;;
    *) echo "usage: sh tools/vk/forward.sh [model.dpf engram.dpf]" >&2; exit 2 ;;
esac
"${CC:-cc}" -std=c17 -ffp-contract=off -O2 -DDF_VK_PROBE -Isrc \
    src/df_common.c src/df_ref.c src/sha256.c src/df_model.c src/df_gguf.c src/df_math.c \
    src/df_trig.c tools/vk/forward.c -lm -lvulkan -o "$work/forward"
glslangValidator -V --target-env vulkan1.2 -DMATRIX src/vk/arithmetic.comp -o "$work/base.spv"
spirv-dis "$work/base.spv" -o "$work/base.asm"
python3 tools/vk/strict.py < "$work/base.asm" > "$work/strict.asm"
spirv-as --target-env vulkan1.2 "$work/strict.asm" -o "$work/matrix.spv"
spirv-val --target-env vulkan1.2 "$work/matrix.spv"
run() { "$work/forward" "$work/matrix.spv" "$@"; }
if [ "$#" = 2 ]; then
    run gt1 "$(pin gt_model_logits)" fixtures/model.ids "$1" "$2"
else
    run tiny "$(pin tiny_gt_logits)" fixtures/tiny.ids fixtures/tiny_gt.gguf fixtures/tiny.gguf
    run mtp "$(pin tiny_mtp_logits)" fixtures/tiny.ids fixtures/tiny_mtp.gguf fixtures/tiny.gguf
fi
