#!/bin/sh
set -eu
path=$0
if [ -L "$path" ]; then path=$(readlink "$path"); fi
root=$(CDPATH='' cd -P "$(dirname "$path")" && pwd)
d=$root/libexec
repo=i64systems/Qwen4-35B-A3B-GT1
cache=${DATUM_MODELS:-"$HOME/.cache/datum/${repo##*/}"}
die() { echo "datum: $*" >&2; exit 2; }
pin() { awk -v key="$1" '$1==key{print $2}' "$root/DIGESTS"; }
hash() {
    if command -v sha256sum >/dev/null; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi
}
check() {
    h=$(hash "$1") || die "could not read $1"
    [ "${h%% *}" = "$2" ] || die "SHA-256 mismatch for $1. Check the file before retrying."
}
fetch() {
    file=$cache/$1
    want=$(pin "$2")
    [ "${#want}" -eq 64 ] || die "missing pin for $1"
    if [ ! -f "$file" ]; then
        [ "${HF_HUB_OFFLINE:-0}" != 1 ] || die "offline and missing $1"
        echo "Fetching $1" >&2
        curl -q -fL --proto '=https' --proto-redir '=https' --retry 3 -C - -o "$file.part" \
             "https://huggingface.co/$repo/resolve/main/$1"
        check "$file.part" "$want"
        mv "$file.part" "$file"
    elif [ "$cmd" = verify ] || [ "$cmd" = pull ] || [ ! "$file.ok" -nt "$file" ] || [ "$(cat "$file.ok")" != "$want" ]; then
        check "$file" "$want"
    else
        return
    fi
    if [ -w "$cache" ]; then printf '%s\n' "$want" > "$file.ok"; fi
}
cmd=${1:-help}
case "$cmd" in
    --version) echo 'Datum GT1 private rc1'; exit;;
    help|--help|-h) echo "datum {pull|verify|chat|serve|replay} [-hf $repo] [--cpu] [options] [receipt]
Downloads 27.25 GB on first use. DATUM_MODELS sets the cache. HF_HUB_OFFLINE=1 blocks downloads."
        exit;;
    pull|verify|chat|serve|replay) shift;;
    *) die "unknown command. Try datum --help";;
esac
case ${1:-} in
    -hf|--hf-repo)
        [ "${2:-}" = "$repo" ] || die "this build supports only $repo"
        shift 2;;
esac
case "$(uname -s)" in
    Darwin) cpu=neon; engine=metal; flag=--metal; target=$d/df_metal.metal;;
    Linux) cpu=avx2; engine=cuda; flag=--ptx; target=$d/df_fwd.ptx
        if ! nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then engine=$cpu; fi;;
    *) die "unsupported platform";;
esac
if [ "${1:-}" = --cpu ]; then engine=$cpu; shift; fi
if [ "$engine" = "$cpu" ]; then target=${DATUM_THREADS:-4}; fi
case "$cmd" in
    pull|verify) [ $# -eq 0 ] || die "unexpected argument $1";;
    replay) [ $# -gt 0 ] || die 'give a receipt file';;
    *) case ${1:-} in ''|--*) :;; *) die "unknown argument $1";; esac;;
esac
prev=
for arg do
    case $prev in
        --kv)
            case $arg in
                0) :;;
                8) if [ "$engine" = cuda ]; then target=$d/df_cache.ptx; fi;;
                *) die 'This bundle supports --kv 0 (binary32) and --kv 8 (experimental)' ;;
            esac;;
    esac
    prev=$arg
done
mkdir -p "$cache"
model=${repo##*/}
# Use the official client for authenticated previews. It handles stored credentials.
if [ "${DATUM_HF_CLI:-0}" = 1 ] && [ "${HF_HUB_OFFLINE:-0}" != 1 ] &&
   { [ ! -f "$cache/$model.dpf" ] || [ ! -f "$cache/$model-engram.dpf" ]; }; then
    hf download "$repo" "$model.dpf" "$model-engram.dpf" --local-dir "$cache"
    [ -f "$cache/$model.dpf" ] && [ -f "$cache/$model-engram.dpf" ] || die 'Incomplete Hub download'
fi
fetch "$model.dpf" gt_model_file
fetch "$model-engram.dpf" gt_table_file
base=$cache/$model.dpf
table=$cache/$model-engram.dpf
case "$cmd" in
    pull) echo "Both files verified in $cache";;
    verify)
        log=$(mktemp)
        trap 'rm -f "$log"' EXIT
        if [ "$engine" = "$cpu" ]; then
            set -- "$d/m2" --backend "$cpu" --threads "$target" --ids "$d/model.ids"
        else
            set -- "$d/m3" "$flag" "$target" --ids "$d/model.ids" --prefill --batch 33
        fi
        "$@" --greedy 27 "$base" "$table" >"$log" 2>&1 || { cat "$log" >&2; exit 1; }
        grep -Fx "logits digest $(pin gt_model_logits)" "$log" || die "reference mismatch on $engine"
        echo "GT1 reference verified on $engine";;
    *) exec "$d/datum-$engine" "$cmd" --target "$target" "$@" "$base" "$table";;
esac
