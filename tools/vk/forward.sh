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
mode=forward
if [ "${1:-}" = --control ]; then
    mode=control
    shift
    [ $# = 2 ] || { echo "expected --control MODEL TABLE" >&2; exit 2; }
    require_file model_file "$1"
    require_file table_file "$2"
elif [ "${1:-}" = --serve ]; then
    mode=serve
    shift
    case $# in
        0) ;;
        2|3)
            require_file gt_model_file "$1"
            require_file gt_table_file "$2"
            if [ $# = 3 ]; then require_file vis_file "$3"; fi ;;
        *) echo "expected --serve [model.dpf engram.dpf [projector.gguf]]" >&2; exit 2 ;;
    esac
elif [ "${1:-}" = --pictures ]; then
    mode=pictures
    shift
    [ $# -le 1 ] || { echo "expected --pictures [projector.gguf]" >&2; exit 2; }
    if [ $# = 1 ]; then require_file vis_file "$1"; fi
else
    case $# in
        0) ;;
        2) require_file gt_model_file "$1"; require_file gt_table_file "$2" ;;
        *) echo "usage: sh tools/vk/forward.sh [model.dpf engram.dpf]" >&2; exit 2 ;;
    esac
fi
build() {
    "${CC:-cc}" -std=c17 -ffp-contract=off -O2 -DDF_VK_PROBE -Isrc \
    src/df_common.c src/df_ref.c src/sha256.c src/df_model.c src/df_gguf.c src/df_math.c \
    src/df_trig.c "$@" -lm -lvulkan -o "$work/forward"
}
glslangValidator -V --target-env vulkan1.2 -DMATRIX src/vk/arithmetic.comp -o "$work/base.spv"
spirv-dis "$work/base.spv" -o "$work/base.asm"
python3 tools/vk/strict.py < "$work/base.asm" > "$work/strict.asm"
spirv-as --target-env vulkan1.2 "$work/strict.asm" -o "$work/matrix.spv"
spirv-val --target-env vulkan1.2 "$work/matrix.spv"
run() { "$work/forward" "$work/matrix.spv" "$@"; }
if [ "$mode" = control ]; then
    build tools/vk/control.c
    run "$(pin model_logits)" fixtures/model.ids "$1" "$2"
    exit
fi
if [ "$mode" = serve ]; then
    serving() {
        "${CC:-cc}" -std=c17 -ffp-contract=off -O2 -Isrc -DDF_SCALAR -DDF_INFERENCE \
            src/datum_chat.c src/datum_serve.c src/df_grammar.c src/df_gen.c src/df_chat.c \
            src/df_json.c src/df_tok.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c \
            src/df_common.c src/sha256.c src/df_pics.c src/df_vis.c src/df_img.c src/df_ref.c \
            "$@" -lm -pthread
    }
    serving -DDF_VK_PROBE tools/vk/serve.c -lvulkan -o "$work/probe"
    if [ $# = 0 ]; then
        serving src/datum.c src/df_run.c -o "$work/reference"
        python3 tools/make_tiny_chat.py fixtures/tiny.gguf README.md "$work/tiny.gguf"
        set -- "$work/tiny.gguf"
    fi
    python3 tools/vk/requests.py "$work/reference" "$work/probe" "$work/matrix.spv" "$@"
    exit
fi
check_picture() {
    want=$(pin "$1")
    shift
    run "$@" > "$work/result" || { cat "$work/result"; exit 1; }
    cat "$work/result"
    got=$(awk '/ digest / {for (i=1;i<NF;i++) if ($i=="digest") print $(i+1)}' "$work/result")
    [ -n "$want" ] && [ "$got" = "$want" ] || { echo "picture mismatch" >&2; exit 1; }
}
if [ "$mode" = pictures ]; then
    if [ $# = 1 ]; then
        build -DTOWER src/df_img.c src/df_vis.c tools/vk/pictures.c
        check_picture vis_rows "$1" fixtures/vis.png
    fi
    build tools/vk/pictures.c
    pic() {
        key=$1
        shift
        check_picture "$key" --backend vk-matrix --script fixtures/pic.script "$@" \
            fixtures/tiny_mtp.gguf fixtures/tiny.gguf
    }
    pic tiny_pic_logits
    pic tiny_pic_logits --stash 3
    pic tiny_pic_logits --stash 7 --prefill --mtp
    pic tiny_pic_gen --gen 12 0
    pic tiny_pic_gen --mtp --gen 12 3
    pic tiny_pic_gen --mtp --prefill --gen 12 7
    exit
fi
build tools/vk/forward.c
if [ "$#" = 2 ]; then
    run gt1 "$(pin gt_model_logits)" fixtures/model.ids "$1" "$2"
else
    run tiny "$(pin tiny_gt_logits)" fixtures/tiny.ids fixtures/tiny_gt.gguf fixtures/tiny.gguf
    run mtp "$(pin tiny_mtp_logits)" fixtures/tiny.ids fixtures/tiny_mtp.gguf fixtures/tiny.gguf
fi
