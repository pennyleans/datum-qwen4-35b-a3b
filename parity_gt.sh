#!/bin/sh
# Parity in one prefill: GT1's gate text (fixtures/p1.ids and the 255 tokens GT1 picks after it,
# fixtures/p1-g255.ids, 4,821 ids) fed whole, with the logits of every position kept. A change that
# keeps the bytes gives the pin gt_p1_g255_all of DIGESTS on each path of the card:
#   pass    --prefill --batch 1024 (the tensor cores on CUDA)
#   short4  --prefill --batch 4 (the kernels of an MTP 3 trunk pass)
#   short8  --prefill --batch 8 --short-kinds 127 (every short-pass product, as in an MTP 7 trunk pass)
#   step    one position at a time, from recorded graphs (decode)
# Equal logits at all 4,821 positions mean the gate's prompt digest and greedy picks are unchanged too.
# For a kernel change this stands in for check.sh's real-model legs; a merge still runs check.sh (the
# tokenizer, the CPU pass, the synthetic MTP drafts).
# usage: sh parity_gt.sh M3 MODULE GT.gguf TABLE.gguf_file [LEGS]
#   M3      the card driver, CUDA or Metal, built as check.sh builds it
#   MODULE  ptx/df_fwd.ptx (CUDA, with df_fwd80.ptx beside it) or src/df_metal.metal (Metal); any build
#   LEGS    a space list of the legs above (default: all four)
# Writes OUT/LEG.log and OUT/LEG.pos (m3 --pos-digests: a line per position). A leg that misses the pin
# names the first position where it differs from a leg that met it, or from OUT/ref.pos if present
# (keep a passing run's .pos there); rerun the ids up to that position with --grid --check avx2 to
# name the layer. With no pin yet, every leg must agree with the first. Exit 0 only if all pass.
set -efu
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-${TMPDIR:-/tmp}/datum-parity-gt}
mkdir -p "$out"
[ $# -ge 4 ] && [ $# -le 5 ] || { echo "usage: sh parity_gt.sh M3 MODULE GT.gguf TABLE.gguf_file [LEGS]" >&2; exit 2; }
m3=$(command -v "$1") && [ -f "$m3" ] || { echo "need the path to m3" >&2; exit 2; }
module=$2; gt=$3; table=$4; legs=${5:-pass short4 short8 step}
ids=$here/fixtures/p1-g255.ids
[ -f "$ids" ] || { echo "missing $ids" >&2; exit 2; }
case $module in *.metal) flag=--metal ;; *) flag=--ptx ;; esac
pin=$(awk '$1 == "gt_p1_g255_all" {print $2}' "$here/DIGESTS")
sum() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | awk '{print $1}'; }
echo "module $module $(sum "$module")"
echo "ids $ids $(sum "$ids") ($(wc -w < "$ids" | tr -d ' ') ids); pin ${pin:-none}"
want=$pin; good=; fail=0
for leg in $legs; do
    case $leg in
        pass) opts="--prefill --batch 1024" ;;
        short4) opts="--prefill --batch 4" ;;
        short8) opts="--prefill --batch 8 --short-kinds 127" ;;
        step) opts= ;;
        *) echo "unknown leg $leg" >&2; exit 2 ;;
    esac
    t0=$(date +%s)
    # shellcheck disable=SC2086
    "$m3" $flag "$module" --ids "$ids" $opts --pos-digests "$out/$leg.pos" "$gt" "$table" > "$out/$leg.log" 2>&1 || true
    d=$(awk '/^logits digest/ {print $3}' "$out/$leg.log")
    s=$(( $(date +%s) - t0 ))
    [ -n "$want" ] || want=$d
    if [ -n "$d" ] && [ "$d" = "$want" ]; then
        echo "PASS: $leg ($opts) logits digest $d, ${s} s"
        [ -n "$good" ] || good=$out/$leg.pos
    else
        fail=1
        echo "FAIL: $leg ($opts) logits digest ${d:-none}, want $want, ${s} s (log $out/$leg.log)"
        ref=$good; [ -f "$out/ref.pos" ] && ref=$out/ref.pos
        if [ -n "$ref" ] && [ -f "$out/$leg.pos" ]; then
            awk 'NR == FNR {h[$1] = $2; next} ($1 in h) && h[$1] != $2 {print "  first position that differs from " FILENAME0 ": " $1 " (argmax " $3 ")"; exit}' FILENAME0="$ref" "$ref" "$out/$leg.pos"
        fi
    fi
done
[ -n "$pin" ] || echo "no pin yet: gt_p1_g255_all $want"
exit $fail
