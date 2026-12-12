# Sourced by check.sh, ask.sh and speed.sh after they set here and out.
cc=${CC:-}
[ -n "$cc" ] || for c in gcc clang cc; do
    if command -v "$c" >/dev/null 2>&1; then cc=$c; break; fi
done
[ -n "$cc" ] || { echo "FAIL: no C compiler (set CC)" >&2; exit 1; }

build_tok() {
    $cc -std=c17 -O2 -Wall -Wextra -I"$here/src" "$here/src/df_tok.c" "$here/src/df_gguf.c" "$here/src/tok.c" -o "$out/tok"
}
