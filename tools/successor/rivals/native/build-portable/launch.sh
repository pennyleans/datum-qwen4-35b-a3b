#!/bin/sh
set -eu
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -ne 2 ]; then
    echo "usage: $0 MAIN.gguf PLE.gguf" >&2
    exit 2
fi
case "${GT_CASE:-real}" in
    real) input="$dir/prompt.ids";;
    tiny) input="$dir/tiny.ids";;
    *) echo 'GT_CASE must be real or tiny' >&2; exit 2;;
esac
export OMP_NUM_THREADS=${GT_THREADS:-3}
export OMP_TARGET_OFFLOAD=DISABLED
unset GGML_BACKEND_PATH
case "$(basename "$0")" in
    run) exec "$dir/gt-native" "$OMP_NUM_THREADS" "$1" "$2" < "$input";;
    run-datum) exec "$dir/gt-datum" "$OMP_NUM_THREADS" 0 256 32 248046 248044 0 "$1" "$2" < "$input";;
    *) exit 2;;
esac
