# Sourced by check.sh, ask.sh and speed.sh after they set here and out.
cc=${CC:-}
[ -n "$cc" ] || for c in gcc clang cc; do
    if command -v "$c" >/dev/null 2>&1; then cc=$c; break; fi
done
[ -n "$cc" ] || { echo "FAIL: no C compiler (set CC)" >&2; exit 1; }

build_tok() {
    $cc -std=c17 -O2 -Wall -Wextra -I"$here/src" "$here/src/df_tok.c" "$here/src/df_gguf.c" "$here/src/tok.c" -o "$out/tok"
}

# Build only the forward pass and the requested backend.
build_ask() {
    $cc $base $omp -DDF_INFERENCE "$here/src/ask.c" "$here/src/df_model.c" "$here/src/df_mod.c" "$here/src/df_gguf.c" \
        "$here/src/df_math.c" "$here/src/df_trig.c" "$here/src/df_common.c" "$here/src/sha256.c" "$@" -lm -o "$out/generate"
}
